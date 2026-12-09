# M21 — Safe Motion & Contact (report)

*All numbers: MuJoCo simulation only, deterministic (no sensor noise), 6-DOF cell, `benchmarks/m21_insertion_results.json`.*

## 1. Formulation & design rationale

**Why.** M19/M20 decide *whether* to place; M14 placed with an open-loop joint-space move that ignores limits-in-the-loop, workspace and contact. M21 adds (a) a constrained task-space controller with a provable safety envelope and (b) force/slip-guarded compliant insertion whose failures are clean BT outcomes.

### 1.1 Jacobian resolved-rate QP
Each control tick (`dt = 8 ms`, 4 physics steps) solves, over joint-velocity increment `dq ∈ R^n`:

```
min_dq   ½ ‖W (J(q) dq − v*)‖² + ½ λ ‖dq‖²
s.t.     max(−dq_max, (q_lo − q)/dt) ≤ dq ≤ min(dq_max, (q_hi − q)/dt)     joint velocity + position limits
         ∇h_i(p)ᵀ J_p(q) dq + α h_i(p) ≥ 0        for every barrier i       CBF
```
`v* = [k_p (p* − p); k_r · rotvec(R* Rᵀ)]` (position + vertical-tool orientation hold, rotation weight 0.3), clipped to `v_max`. `J` is the 6×n site Jacobian (`mj_jacSite`). Solved with SciPy SLSQP (n ≤ 6, analytic gradients, no new dependency). The command is integrated `q_cmd ← clip(q_cmd + dq·dt)` and written to the position actuators.

### 1.2 Control Barrier Function envelope
Safe set `C = {p : h_i(p) ≥ 0}`. Forward invariance of `C` follows if

```
ḣ_i(x) + α h_i(x) ≥ 0     with   ḣ_i = ∇h_i · J_p dq
```
(then `h(t) ≥ h(0) e^{−αt} ≥ 0`). Barriers: six workspace half-spaces `h = n·p − d` (box) and keep-out spheres `h = ‖p − c‖ − r`. The rows are linear in `dq`, so they drop straight into the QP. `dq = 0` satisfies every row while `h ≥ 0`, so the problem is feasible inside `C`; if the solver ever fails, the controller returns the **safe stop** (clipped zero) and counts a `fallback`.

*Design decision:* `h`, `∇h`, `J` are evaluated at the **commanded** configuration `q_cmd` (the virtual state the QP integrates), not the measured one. Evaluating at the measured tip let the actuator lag carry the arm 39 mm through the floor barrier in the first implementation; at `q_cmd` the guarantee on the command is exact (`min h_cmd ≥ 0` in tests) and the measured tip deviates only by the actuator tracking error (`min_h_actual`, reported separately, ≥ −4 mm in tests).

### 1.3 Impedance (admittance) law and insertion
Per axis, `x` = commanded-pose offset, `f` = measured contact-force error, semi-implicit Euler:

```
M ẍ + D ẋ + K x = f
```
* **Z (force regulation, K = 0):** `f = F_z − F_preload` (`F_z` = upward reaction of the fixture on the part). Reaction above the 2 N preload lifts the command, below pushes down: `ẋ = f/D` (D = 150 N s/m → 13 mm/s at 2 N).
* **XY (compliance, K = 150 N/m, D = 60):** `f = F_xy`; the tool yields along the contact force instead of building lateral force.
* **Spiral search** (only after contact with no downward progress for 0.15 s): Archimedean spiral, pitch 1 mm, 1.5 rev/s, bounded at 4 mm radius.
* Command: `target = nominal + spiral + (x_xy, z_ref + x_z)`, executed through the QP/CBF controller (so insertion also respects limits and workspace).

### 1.4 Wrench and slip sensing
* **Wrench:** `ContactWrenchMonitor` sums `mj_contactForce` over contacts between the part and the fixture rails, rotated to world with the contact frame and sign-corrected by geom order; torque about the part COM = Σ `r × f + t_contact`. Unit test: a resting part reads `F_z = m g` upward.
* **Slip residual:** `SlipMonitor` latches the part pose in the tool frame at insertion start; residual = translation drift (mm) and rotation angle `acos((tr(R₀ᵀR) − 1)/2)` (deg).
* **Abort thresholds:** `|F| > 12 N` or `F_lat > 8 N` → *Jam: contact force …*; spiral radius exhausted or timeout → *Jam: no insertion …*; slip > 2 mm or 4° → *Slip: …*.

### 1.5 BT integration
`_stage` maps a failure reason prefix to a blackboard fault (`Jam…` → `jam`, `Slip…` → `slip`, `Missed grasp…` → `missed_grasp`). New subtree `PlaceWithRecovery = Fallback[Place, Sequence[CanReplace (fault=slip ∧ place_retries < 1), Count, ReleaseRetreat, PerceiveWithRecovery, GraspWithRecovery, Transit, Place]]`. **Jam / force → straight to `FAILED_SAFE_STOP`** (retrying into a jammed fixture is unsafe); slip → one re-grasp/re-place, then safe stop.

## 2. File-by-file architecture & data flow

```
src/manipulation/qp_controller.py   Barrier/HalfSpaceBarrier/SphereBarrier, workspace_box_barriers, cbf_rows,
                                    joint_step_bounds, solve_velocity_qp, QPTaskController (step/move_to), QPMoveResult
src/manipulation/compliance.py      ImpedanceLaw, ContactWrenchMonitor, SlipMonitor, InsertionConfig,
                                    CompliantInserter → InsertionResult (success, kind, peaks, trace)
src/task_execution/cell_ops.py      CellOps(insertion=…, place_offset_mm=…, workspace_m=…): place() → open-loop (default,
                                    unchanged) or _place_compliant(): hover → QP descent → release | retract + failure
src/task_execution/fixture_tree.py  fault mapping (jam/slip), PlaceWithRecovery, TreeConfig.max_place_retries
experiments/run_m21_insertion_benchmark.py  stiff vs compliant sweep → benchmarks/m21_insertion_results.json
tests/unit/test_m21_qp_compliance.py        17 tests (QP limits, CBF inequality, impedance, wrench/slip, BT faults)
tests/integration/test_m21_safe_motion.py   8 MuJoCo tests (arm QP limits, workspace/obstacle CBF, insertion, aborts)
```
Data flow in `Place`: `Transit` (hover) → `_mv` to 14 mm above seat → `CompliantInserter.run` loop {read wrench + slip → guards → impedance offsets → target → `QPTaskController.step` (QP + CBF → `q_cmd` → 4 physics steps)} → seated: release/retreat/observe; otherwise retract 40 mm holding the part, return `(False, "Jam…"/"Slip…")` → BT.

## 3. Recovery / failure edge cases

| Case | Behaviour |
|---|---|
| Solver failure / infeasible rows | safe stop (`dq` clipped zero), `fallbacks` counter incremented |
| Target outside workspace / below floor | CBF holds the command on the boundary; `move_to` returns `stopped by CBF (ws_z_min)`, never crosses |
| Joint position / velocity limit | box constraints on `dq`; a state outside a limit may only move back toward it |
| Part on rail edge (lateral error beyond clearance) | Z force-regulated (≈2 N), XY yields, spiral search; success if the part drops in |
| Force > limit (12 N) | `Jam: contact force…` → retract → `FAILED_SAFE_STOP`, no Verify |
| Pocket unreachable (> 4 mm search) | `Jam: no insertion within 4.0 mm search radius` → safe stop |
| In-hand slip (injected 4 mm) | `Slip: …` → one re-grasp/re-place; persistent → safe stop (bounded, unit-tested) |
| Seated but off-centre | accepted by insertion; the existing 5 mm verification gate still decides success |
| Stiff baseline | same loop with compliance off and abort guards disabled (force only logged); stalls ≥ 1 s → jam |

Known limits: the jam threshold is a force on the part from the **fixture geoms only** (simulator ground truth, not a modelled F/T sensor); compliance does not centre the part inside the pocket (clearance ±5 mm) — it only prevents force build-up on the rails; the outcome near the capture boundary (≈ 8–10 mm) is contact-dynamics sensitive.

## 4. Benchmark before / after

Lateral fixture-localisation error injected along Y (pocket clearance ±5 mm/side; success = BT `SUCCESS` incl. the 5 mm verify gate). `stiff` = M14-style descent (force logged only); `compliant` = M21. One deterministic run per cell (no noise), so no confidence intervals are claimed.

| Y error (mm) | stiff: outcome / peak F (N) / lateral (N) | compliant: outcome / peak F (N) / lateral (N) |
|---|---|---|
| 0 | SUCCESS / 0.0 / 0.0 | SUCCESS / 0.0 / 0.0 |
| 4 | SUCCESS / 0.0 / 0.0 | SUCCESS / 0.0 / 0.0 |
| 7 | SUCCESS / 12.0 / 5.4 | SUCCESS / 6.1 / 2.8 |
| 8 | SAFE_STOP (outside 5 mm gate) / 12.2 / 7.2 | SUCCESS / 6.6 / 3.6 |
| 10 | SAFE_STOP (jam) / 18.2 / 7.7 | SAFE_STOP (force abort at 12 N) / 12.0 / 1.2 |
| 12 | SAFE_STOP (jam) / 23.0 / 7.7 | SAFE_STOP (search exhausted) / 3.0 / 2.2 |

Summary: in the capture range (7–8 mm) compliance halves peak contact force (12.0 → 6.1 N at 7 mm) and recovers the 8 mm case (1/1 vs 0/1); beyond capture it aborts at ≤ 12 N (vs 18–23 N) instead of grinding into the rails. Nominal (0–4 mm) behaviour is unchanged.

QP/CBF checks (integration): reach within limits (`max|dq| ≤ 0.8 rad/s`, joint margin ≥ 0, 0 fallbacks); floor barrier — commanded `min h ≥ 0`, measured ≥ −4 mm; keep-out sphere — barrier active, `min h ≥ 0`.
