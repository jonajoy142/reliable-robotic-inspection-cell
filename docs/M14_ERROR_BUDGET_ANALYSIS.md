# M14 Phase 1: Baseline M13 Precision Error Budget Analysis

**Scope:** Investigation and non-invasive instrumentation only (`dt = 0.002 s`, MuJoCo simulation). Zero modifications were made to the existing controller (`RobotController`), IK solvers, calibration transforms, camera/localiser estimators, MuJoCo XMLs, `config/fixture_m13.yaml`, or historical M1–M13.5 artifacts.

---

## 1. Instrumentation & M13 Reproduction Verification

- **Module:** [`src/evaluation/error_budget.py`](../src/evaluation/error_budget.py) (`FixtureErrorBudgetInstrumentor`, `decompose_trial_error_budget`) and [`experiments/run_m14_error_budget.py`](../experiments/run_m14_error_budget.py).
- **Exact M13 Reproduction (`40` trials: `3dof`/`6dof` × `aligned_yaw`/`randomised_yaw` × `10` seeds `[7..97]`):** Every trial reproduced [`benchmarks/m13_fixture_results.json`](../benchmarks/m13_fixture_results.json) (`max |Δxy| < 1e-3 mm`, `max |Δyaw| < 1e-3 deg`, bitwise match `0.00e+00` verified on `seed=7`).
- **Telescoping Closure Verification:** Every signed component vector in the true fixture frame sums identically to final measured `FixturePlacementMetrics` (`max closure residual = 9.93e-16 mm` XY, `5.68e-14 deg` yaw across all `40` trials).

---

## 2. Quantified M13 Error Budget (`6-DOF` vs. Preserved `3-DOF` Baseline)

From [`benchmarks/m14_baseline_error_budget.json`](../benchmarks/m14_baseline_error_budget.json) and [`benchmarks/m14_baseline_error_budget.csv`](../benchmarks/m14_baseline_error_budget.csv), where `|e|` is the mean XY error vector norm per component and `proj` is its signed projection along the final XY error direction (`Σ proj == Final XY mean`):

### A. `6-DOF` (`robot_6dof_arm.xml`) Error Budget (`10` Seeds Each)

| Error Component | `aligned_yaw` `\|e\|` mean (rms / max) | `aligned_yaw` `proj` | `aligned_yaw` `\|yaw\|` mean | `randomised_yaw` `\|e\|` mean (rms / max) | `randomised_yaw` `proj` | `randomised_yaw` `\|yaw\|` mean |
|---|---:|---:|---:|---:|---:|---:|
| `1. Fixture Target` (`cam -> marker -> fixture`) | **`1.661 mm`** (`1.661 / 1.661`) | **`+1.640 mm`** | **`0.778°`** | **`1.661 mm`** (`1.661 / 1.661`) | **`+1.073 mm`** | **`0.778°`** |
| `2. Place IK` (`PLACE_DESCEND` DLS residual) | `0.024 mm` (`0.024 / 0.025`) | `+0.007 mm` | `0.000°` | `0.024 mm` (`0.024 / 0.025`) | `+0.013 mm` | `0.000°` |
| `3. Place Ctrl` (`tool_tip` steady-state error) | **`0.546 mm`** (`0.549 / 0.623`) | `+0.300 mm` | `0.025°` | **`0.997 mm`** (`1.090 / 2.128`) | **`+0.647 mm`** | `0.087°` |
| `4. Pick + Grasp` (residual held offset at `C2`) | `0.293 mm` (`0.301 / 0.400`) | `+0.262 mm` | `0.081°` | `0.512 mm` (`0.574 / 0.913`) | `+0.326 mm` | `0.107°` |
| `5. In-Hand Slip` (`lift + transit` `C2 -> C4`) | `0.284 mm` (`0.291 / 0.413`) | `-0.016 mm` | `0.033°` | **`0.842 mm`** (`1.214 / 2.906`) | **`+0.542 mm`** | `0.182°` |
| `6. Release + Drop` (`C4 -> C5` `2 mm` drop + settle) | `0.101 mm` (`0.102 / 0.129`) | `+0.075 mm` | `0.007°` | `0.297 mm` (`0.327 / 0.499`) | `+0.256 mm` | `0.097°` |
| `7. Retreat Shift` (`C5 -> C6`) | `0.000 mm` (`0.000 / 0.000`) | `0.000 mm` | `0.000°` | `0.000 mm` (`0.000 / 0.000`) | `0.000 mm` | `0.000°` |
| **Total Final Error (`C6`)** | **`2.268 mm`** (max `2.563`) | **`+2.268 mm`** | **`0.786°`** | **`2.856 mm`** (max `4.155`) | **`+2.856 mm`** | **`0.852°`** |

### B. `3-DOF` Historical Comparison (`fixture_task_3dof.xml`)

| Metric | `3-DOF aligned_yaw` | `3-DOF randomised_yaw` |
|---|---:|---:|
| Final XY mean (max) | `2.973 mm` (`5.861 mm`) | `5.594 mm` (`8.787 mm`) |
| Final `\|yaw\|` mean (max) | `4.919°` (`21.419°`) | `59.695°` (`120.701°`) |
| `fixture_target` XY (`\|e\|` / proj) | `1.661 mm` / `+0.514 mm` | `1.661 mm` / `+0.211 mm` |
| `place_ctrl` XY (`\|e\|` / proj / settled) | `1.318 mm` / `+0.469 mm` (`8/10`) | `4.039 mm` / `+3.589 mm` (`0/10`) |
| `in_hand_slip` XY (`lift / transit`) | `1.324 mm` (`2.076` / `0.964 mm`) | `1.492 mm` (`2.209` / `1.288 mm`) |
| `release_settle` XY / Rail contacts | `0.884 mm` / `2/10` | `0.820 mm` / `10/10` |

![M14 Baseline Error Budget Dashboard](../benchmarks/m14_baseline_error_budget.png)

---

## 3. Dominant Error Sources Identified on `6-DOF`

1. **#1 Systematic Target Error — Reference Marker -> Fixture Chain (`1.661 mm` XY, `0.778°` yaw; `72.3%` of `aligned_yaw` XY error, `99.0%` of `aligned_yaw` yaw error):**
   - `InspectionFrameTree` camera extrinsics (`T_world_base @ T_base_camera` vs. `frame.extrinsics.T_world_camera`) have `0.000 mm` discrepancy, and `BracketLocaliser` locates the marker centroid itself to `0.396 mm`.
   - However, `0.778°` marker yaw error (from `640×480`, `stride=2` depth/RGB 1–99% bounding estimation on a fixed planar fiducial) is amplified across `marker_offset_in_fixture_m = [-0.110, 0.0, 0.001]` (`110 mm * sin(0.778°) = 1.494 mm`), producing a constant `[+0.365, -1.621] mm` (`1.661 mm`) fixture-target offset on every single trial before motion even begins.
   - Without eliminating this `1.661 mm` floor, `1.0 mm` and `0.5 mm` fixture clearance gates cannot pass.
2. **#2 Controller Steady-State Deadband & Dynamic Lag at `PLACE_DESCEND` (`0.546 mm` aligned, `0.997 mm` mean / `2.128 mm` max randomised):**
   - `Place IK` itself is accurate to `0.024 mm` and `0.000°`, yet `RobotController.move_to_rad` exits settling on the first step inside `position_tolerance_rad = 0.005 rad`. At `~0.54 m` radial reach, `0.005 rad` permits up to `~2.7 mm` of Cartesian residual; gravitational torque droop adds systematic negative joint offset (`J1/J2 ≈ -0.92 mrad` aligned), while `randomised_yaw` trials with large wrist reorientations (`seed=57` at `92.1°`, `seed=27` at `-102.3°`, `seed=37` at `-116.4°`) retain `1.16–2.13 mm` placement-controller error.
3. **#3 Rapid Wrist-Yaw Transit Slip (`0.284 mm` aligned vs. `0.842 mm` mean / `2.906 mm` max randomised):**
   - On `aligned_yaw`, `wrist_yaw_joint` barely turns and `transit_slip` is `0.222 mm` (`max 0.325 mm`). On `randomised_yaw` seeds requiring `69°–116°` in-hand reorientation during the single `0.9 s` `PLACE_APPROACH` move (`seed=57`: `92.1° -> 2.981 mm` transit slip; `seed=7`: `74.4° -> 2.041 mm`; `seed=37`: `-116.4° -> 1.283 mm`), angular acceleration shifts the off-center bracket key inside the closed fingers.
4. **Secondary Contributors:**
   - **Pick Perception & Grasp Shift (`0.293–0.512 mm` residual at `C2`):** `BracketLocaliser` bracket XY error (`0.389–0.409 mm`) plus `PICK_DESCEND` controller offset (`1.35 mm`) is partially centered laterally along the jaw-closing axis by parallel fingers, leaving `0.29–0.51 mm` longitudinal/yaw residual clamped in-hand.
   - **Release Drop (`0.101–0.297 mm`):** `place_clearance_m = 0.002 m` drops the bracket `2 mm` vertically upon jaw opening (`0` rail contacts on `6-DOF` vs. `2/10` and `10/10` on `3-DOF`); `retreat_shift` on `6-DOF` is `0.000 mm`.

---

## 4. Verification & Next M14 Phase Target

- All `3` new M14 unit checks in [`tests/unit/test_m14_error_budget.py`](../tests/unit/test_m14_error_budget.py) pass (`0.839 s`), verifying exact rotated-frame closure (`< 1e-12`), live MuJoCo non-invasive hook restoration, and `40`-trial parity against `m13_fixture_results.json`.
- **Measured priority order for M14 Phase 2 (after approval):** (1) precision fiducial/marker & bracket RGB-D estimation (`640×480 stride=2` -> full-res subpixel/planar pose fitting) + explicit calibration residual estimator, (2) tighter fine-approach controller settling / gravity-or-Cartesian trim, (3) yaw-rate-limited transit & pre-grasp/release clearance (`2 mm -> <= 0.5 mm`). Sub-millimetre pass rates will be reported only after Phase 2 measurement across all 4 clearances (`5, 2, 1, 0.5 mm`).
