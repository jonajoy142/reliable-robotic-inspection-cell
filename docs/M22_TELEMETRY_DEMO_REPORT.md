# M22 — Live Telemetry, Fault Console & Interactive Demo (report)

*MuJoCo simulation only. Stdlib only (ANSI escapes + `json`/`threading`/`queue`); no curses/rich.*

## 1. Design rationale

M19–M21 produce correct behaviour but it is invisible: a run yields one outcome string. M22 makes every tick observable and lets an operator provoke faults live, **without touching the BT engine or the nominal code path**.

* **Observation by trace tap.** `Node.tick` already appends `(name, status)` to a trace list. `run_instrumented_mission` passes a `list` subclass whose `append` also calls the recorder, so every node tick yields a frame while `bt.py`/`blackboard.py` stay unmodified. It has the same semantics as `run_fixture_mission` (unit-tested equal trace/outcome).
* **Contact channels via a sample hook.** Force, slip and CBF margin only exist inside the 8 ms insertion loop, so `CellOps.sample_hook(dict)` is called every insertion tick (`None` by default → zero cost). The recorder thins this to one `RUNNING` frame per 5 samples.
* **Faults are tick-synchronised commands.** Any thread `submit`s; only the mission thread `poll`s (once per node tick and per insertion sample) and mutates `CellOps` through small public methods. Nothing submitted ⇒ `poll` is a no-op.

## 2. Telemetry schema (`src/telemetry/stream.py`)

`TelemetryFrame` (one JSON object per line in the JSONL export; non-finite floats → `null`):

| field | meaning |
|---|---|
| `tick` | node-event index within the cycle (insertion samples carry the current index) |
| `node`, `status` | active BT node; `SUCCESS`/`FAILURE`/`RUNNING` |
| `cycle_ms` | wall-clock ms since cycle start |
| `sigma_mm`, `marker_residual_mm` | from the latest `Observation` on the blackboard (M20) |
| `fz_n`, `fxy_n` | vertical / lateral contact force on the part from the fixture (M21 wrench monitor) |
| `slip_mm` | in-hand slip residual (M21) |
| `h_min_mm` | smallest CBF barrier margin of the commanded state (M21), `null` outside insertion |
| `faults` | active injected faults |
| `outcome` | `SUCCESS`/`FAILED_SAFE_STOP` on the final frame only (`node="Mission"`) |

`TelemetryStream(ring_size=512, jsonl_path=None)`: `emit`, `frames()`, `latest`, `subscribe(cb)`, `read_jsonl(path)`; JSONL is line-flushed so a crash keeps the record. `KPITracker`: cycles, success rate, safe-stops, **recoveries = recovery-counter increments** (`reobserve_attempts`, `recalibrations`, `grasp_retries`, `place_retries` from the blackboard write log), mean cycle ms.

## 3. Fault-injection hooks (`src/telemetry/fault_injector.py`, `CellOps`)

| command | `CellOps` hook | lifetime | effect |
|---|---|---|---|
| `noise [mm=0.7]` | `set_noise` | until `clear` | sensor noise → σ above gate → reobserve |
| `drift [mm=3.0]` | `set_marker_drift` | until `clear` | marker residual > 1 mm → recalibrate → stop |
| `occlude [n=2]` | `occlude` | one-shot | next *n* localisations fail → reobserve |
| `slip [mm=4.0]` | `arm_slip` | one-shot | 4 mm in-hand shift early in next insertion → `Slip` → put back, re-grasp, re-place |
| `jam` | `set_jam` | until `clear` | 7 mm lateral error on the rails + 3 N force limit → `Jam` → safe stop |
| `clear` | `clear_faults` | – | restores constructor baseline |

State machine: `submit` (validated, thread-safe queue) → waiting until `at_tick` → applied by `poll` (logged `(tick, cmd, value)`) → persistent faults stay in `active()`; one-shots retire when `CellOps` reports them consumed (`slip_pending_mm == 0`, `occlude_pending == 0`). `bind(ops)` re-applies persistent state to the fresh `CellOps` of the next cycle.

**Side fix found by the slip scenario.** Releasing a slipped part where the arm stands dropped it on the fixture rails, and the next observe sweep (low, base yaw 90°) pushed it across the table. The slip branch now runs `PutBack` (`CellOps.put_back`: return to the pick spot, release, lift to hover, then observe) instead of `ReleaseRetreat`; the BT falls back to `release_and_retreat` for ops without `put_back`. Unit test `test_slip_then_replace_succeeds` still holds.

## 4. Scenario matrix (`src/telemetry/scenarios.py`; all asserted by `tests/integration/test_m22_demo_scenarios.py`)

| scenario | injected at tick 0 | expected path | outcome | frames |
|---|---|---|---|---|
| `nominal` | – | Perceive → Grasp → Transit → Place → Verify | SUCCESS | 43 |
| `noise` | noise 0.7 mm | Gate rejects σ 0.51 > 0.5 → reobserve (fusion) → place | SUCCESS | 58 |
| `occlude` | occlude 2 | Localise fails ×2 → reobserve | SUCCESS | 56 |
| `drift` | drift 3 mm | residual 2.9 mm → recalibrate once → still drifted | FAILED_SAFE_STOP | 23 |
| `slip` | slip 4 mm | `Slip` → PutBack → Perceive → Grasp → Transit → Place | SUCCESS (`place_retries=1`) | 59 |
| `jam` | jam | `Jam: contact force 3.0 N` → retract → safe stop, no Verify | FAILED_SAFE_STOP | 34 |

Also tested: injector inert in nominal (`faults == ()` on every frame), faults do not leak into the next run, JSONL rows equal ring frames.

## 5. CLI usage

```
python3 experiments/run_m22_live_demo.py --headless --scenario slip --jsonl out.jsonl [--hud]
python3 experiments/run_m22_live_demo.py            # interactive HUD, needs a TTY
```
Keys: `n` noise, `d` drift, `s` slip, `o` occlude, `j` jam, `c` clear, `q` quit. Cycles repeat until `q`; `jam`/`noise`/`drift` act on the *next* placement/observation; `slip` applies within the current insertion if pressed during Place. HUD panels: BT path (last 8 nodes, coloured), σ vs clearance gate, marker residual vs drift threshold, Fz/Fxy/slip bars against abort limits, CBF margin (red if ≤ 0), active faults, rolling KPIs. `render(...)` is a pure function (unit-tested after stripping ANSI); `LiveHUD` repaints in place at ≤ 20 Hz.

## 6. Edge cases and limits
* Interactive mode refuses to start without a TTY (use `--headless`).
* `jam` is a modelled obstruction (lateral error + tight limit), not a physical blockage; it needs insertion mode (the demo always uses it).
* `cycle_ms` is wall-clock, so it is the only non-deterministic telemetry field.
* The HUD snapshot in headless mode uses default limits, not those of the specific `CellOps`.
* Frame rate of contact data is every 5th insertion tick (40 ms); the abort logic itself still sees every tick.
