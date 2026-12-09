# M19 — Behavior-Tree Execution Core (report)

## 1. Formulation & design rationale

**Why a behavior tree (BT).** The M14 fixture pipeline was a hard-coded `run_trial` script: any fault ended the trial. A BT makes the mission a *data structure* whose control flow (sequence, fallback, bounded retry) is explicit, testable with scripted fakes, and traceable tick-by-tick. Control is deterministic — no learned policy, no randomness in the engine.

**Tick semantics.** Each node's `tick(bb)` returns one of `SUCCESS | FAILURE | RUNNING`.

| Node | Rule |
|---|---|
| `Sequence` | tick children in order; first `FAILURE` → `FAILURE`; `RUNNING` child is resumed next tick (index kept); all succeed → `SUCCESS`. Index resets on any terminal result. |
| `Fallback` | tick children in order; first `SUCCESS` → `SUCCESS`; all fail → `FAILURE`. |
| `RetryUntilSuccess(n, key)` | re-tick child after `FAILURE` (child reset) until `blackboard[key] ≥ n` → `FAILURE`; counter zeroed on success. |
| `Condition` | pure predicate on blackboard → `SUCCESS/FAILURE`. |
| `Action` | synchronous `fn(bb)->Status`; **exceptions become `FAILURE`** with `last_error` logged (deterministic fault capture). |
| `AsyncAction` | generator-backed multi-tick action; yields `None` while `RUNNING`. |

`run_tree` ticks the root until it leaves `RUNNING` (cap `max_ticks=1000`, else `FAILURE` + `last_error`). Every node appends `(name, status)` to a trace, so a run is a replayable log.

**Recovery as a Fallback chain.** Recovery is *structure*, not exceptions: `Fallback[primary, recovery_1, recovery_2, …]`. A recovery subtree is guarded by a `Condition` on `blackboard["fault"]`, so only the fault class it handles can enter it. The root is `Fallback[Mission, SafeStop]`; `SafeStop` always returns `FAILURE` after halting, so the tree can never report success on a stopped mission.

## 2. File-by-file architecture & data flow

```
src/task_execution/
  bt.py            Status, Node, Condition, Action, AsyncAction, Sequence, Fallback,
                   RetryUntilSuccess, run_tree          (engine, no deps)
  blackboard.py    Blackboard: get/set/require/incr/snapshot + append-only write log
  fixture_tree.py  Observation, TreeConfig, FixtureOps (Protocol), build_fixture_tree,
                   run_fixture_mission → (outcome, blackboard, trace)
  cell_ops.py      CellOps: adapter FixtureOps → FixtureTaskCell (MuJoCo) primitives
tests/unit/test_m19_behavior_tree.py          scripted FakeOps, every recovery path
tests/integration/test_m19_tree_on_cell.py    nominal placement on real 6-DOF cell (≤ 1 mm)
```

**Blackboard.** Single shared state; every `set` is logged `(key, value)` so state changes are traceable. Keys: `observation`, `fault ∈ {None, missing, noisy, drift, missed_grasp, motion, verify_failed}`, `fail_reason`, counters (`reobserve_attempts`, `recalibrations`, `grasp_retries`), `outcome ∈ {SUCCESS, FAILED_SAFE_STOP}`, `last_error`.

**Dependency inversion.** `fixture_tree.py` depends only on the `FixtureOps` protocol (`observe, localise, grasp, transit, place, verify, release_and_retreat, recalibrate, safe_halt`). Unit tests inject a scripted `FakeOps`; `CellOps` binds the same protocol to MuJoCo. The tree is thus tested without a simulator.

**Node hierarchy (`build_fixture_tree`).**

```
Root = Fallback
├─ Mission = Sequence
│   ├─ PerceiveWithRecovery = Fallback
│   │   ├─ Perceive = Sequence[ Observe, Localise, Gate ]
│   │   ├─ RecalibrateSubtree = Sequence[ IsDrift?, Recalibrate, Perceive ]
│   │   └─ ReobserveSubtree = RetryUntilSuccess(max_reobserve=3)
│   │          └─ Sequence[ IsTransient? (missing|noisy), Perceive ]
│   ├─ GraspWithRecovery = Fallback
│   │   ├─ Grasp
│   │   └─ RegraspSubtree = Sequence[ CanRegrasp?, CountRegrasp, ReleaseRetreat,
│   │                                  PerceiveWithRecovery, Regrasp ]
│   ├─ Transit
│   ├─ Place
│   └─ Verify          (5.0 mm clearance gate → outcome=SUCCESS)
└─ SafeStop            (safe_halt, outcome=FAILED_SAFE_STOP, returns FAILURE)
```

**Gate node.** Reads `Observation(found, sigma_mm, marker_residual_mm)`. Priority: drift (`marker_residual_mm > drift_threshold_mm`) → `fault="drift"`; else `sigma_mm > max_sigma_mm` → `fault="noisy"`; else clears the fault.

## 3. Fault-recovery state transitions

| Fault (`bb.fault`) | Detected by | Recovery path | Budget | On exhaustion |
|---|---|---|---|---|
| `missing` (pose not found) | `Localise` | `ReobserveSubtree` re-runs Perceive | `max_reobserve=3` | SafeStop |
| `noisy` (σ > budget) | `Gate` | `ReobserveSubtree` | `max_reobserve=3` | SafeStop |
| `drift` (marker residual > thr.) | `Gate` | `RecalibrateSubtree` (Recalibrate → Perceive) | `max_recalibrate=1` | SafeStop |
| `missed_grasp` (lift gain < min) | `Grasp` | `RegraspSubtree` (release, re-perceive, regrasp) | `max_grasp_retries=1` | SafeStop |
| `motion` (collision/IK/timeout) | `Grasp/Transit/Place` | none — fail fast | — | SafeStop |
| `verify_failed` (> 5 mm) | `Verify` | none | — | SafeStop |

State machine view: `PERCEIVE → (gate ok) GRASP → TRANSIT → PLACE → VERIFY → SUCCESS`; any unrecovered `FAILURE` propagates to the root Fallback → `SAFE_STOP`.

**Edge cases.**
- Drift is *not* reobserved: `IsTransient?` rejects `drift`, so re-measuring a drifted marker cannot mask it. Persistent drift ⇒ one recalibration, second gate fails ⇒ SafeStop.
- A failed recalibration (`recalibrate()` False) or exhausted budget fails the subtree immediately.
- Regrasp re-enters `PerceiveWithRecovery`, so a bracket knocked by a missed grasp is re-localised (and can itself reobserve/recalibrate).
- A `Sequence` that fails resets its index, so a retried subtree restarts cleanly; `RetryUntilSuccess` calls `child.reset()` between attempts.
- Exceptions anywhere in an `Action` map to `FAILURE` rather than crashing the mission.
- Reobserve count nuance: 1 initial Perceive + up to 3 retries = 4 localisations.

## 4. Benchmark before/after

| Metric | Before (M14 `run_trial`) | After (M19) |
|---|---|---|
| Fault handling | script aborts on first failure | 6 fault classes routed; 3 with bounded recovery |
| Nominal placement (6-DOF, tree-on-cell) | n/a | success, XY error ≤ 1.0 mm (integration test) |
| Unit-tested recovery paths | 0 | 16 unit tests (3 engine + scripted-ops recovery: transient miss, σ, drift, persistent drift, failed recal, missed/repeated grasp, …) |
| Unsafe termination | possible | every non-success ends in `FAILED_SAFE_STOP` with gripper opened |

M19 added no new accuracy; its contribution is controllable, traceable fault semantics. Perception uncertainty feeding the Gate is delivered in M20.
