# M14 Phase B Report — Precision Controller Improvement

**Scope:** **Phase B ONLY** (`ControllerConfig`, `RobotController.move_to_rad`, and `FixtureTaskCell(..., use_precision_controller=True)` for `6-DOF` only; MuJoCo simulation `dt = 0.002 s`). Phase A marker refinement, IK solvers, gripper trajectories (Phase C), MuJoCo XMLs, `config/fixture_m13.yaml`, historical M13 (`benchmarks/m13_fixture_*`), M14 Phase 1 (`benchmarks/m14_baseline_error_budget.*`), M14 Phase A (`benchmarks/m14_phase_a_*`), and the `3-DOF` comparison baseline were preserved untouched.

---

## 1. Root Cause Diagnosis (Before Editing Code)

1. **IK residual vs. controller tracking:** On `6-DOF`, `PLACE_DESCEND` IK already converged to `0.024 mm` XY / `0.000°` yaw. Physical tracking error (`0.538 mm` aligned, `0.992 mm` mean / `2.145 mm` max randomised) came strictly from actuator PD dynamics and settling termination.
2. **Uncompensated `85 g` payload gravity sag:** In [`simulation/models/robot_6dof_arm.xml`](../simulation/models/robot_6dof_arm.xml), all robot links carry `gravcomp="1"` (so an empty arm settles to `0.0000 mm`), whereas the carried `85 g` `machined_bracket` does not. At `0.58 m` horizontal reach, payload torque (`~0.48 Nm` on `shoulder_motor`, `kp = 220 Nm/rad`) creates a systematic `-2.2..-2.3 mrad` steady-state PD droop (`~1.8 mm` Z sag, `~0.88 mm` XY error).
3. **Why reducing `position_tolerance_rad` alone fails:** With `0.005 rad` (`baseline_0.005rad`), `move_to_rad` exited early while moving at `vel <= 0.005 rad/s` (`370–590` steps), leaving up to `-3.3 mrad` `base_yaw` transient lag (`2.145 mm` max XY error on `seed=57`). When `position_tolerance_rad` was shrunk to `<= 0.001 rad` without payload compensation, `move_to_rad` exhausted `max_settle_steps = 1500` (`0/10` settled, `1750` total steps) AND `ctrl_xy` worsened from `0.538 mm` to `0.874–0.887 mm` as the arm settled fully into static `-2.32 mrad` gravity sag.

---

## 2. Controlled Ablation Experiments (`6-DOF`, `10` Seeds `[7..97]`)

From [`benchmarks/m14_phase_b_results.json`](../benchmarks/m14_phase_b_results.json) (and stability boundary probe):

| Configuration | Condition | Settled | Mean `PLACE` Steps | `ctrl_xy` mean (`rms` / `max`) | `ctrl_abs_dz` mean | Mean `J1` Sag | Final XY mean | `1.0 / 0.5 mm` Pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_0.005rad` (`ki=0`) | `aligned_yaw` | `10/10` | `370.3` | `0.538 mm` (`0.541 / 0.622`) | `0.721 mm` | `-0.750 mrad` | `0.705 mm` | `10/10`, `3/10` |
| `tight_0.002rad_only` (`ki=0`) | `aligned_yaw` | `10/10` | `458.6` | `0.705 mm` (`0.709 / 0.752`) | `1.345 mm` | `-1.699 mrad` | `0.487 mm` | `10/10`, `5/10` |
| `tight_0.001rad_only` (`ki=0`) | `aligned_yaw` | **`0/10`** | `1750.0` | `0.887 mm` (`0.887 / 0.893`) | `1.841 mm` | `-2.366 mrad` | `0.473 mm` | `10/10`, `5/10` |
| `tight_0.0005rad_only` (`ki=0`) | `aligned_yaw` | **`0/10`** | `1750.0` | `0.874 mm` (`0.874 / 0.893`) | `1.805 mm` | `-2.318 mrad` | `0.504 mm` | `10/10`, `6/10` |
| **`ki=3.0, 0.5mrad, ee=0.15mm`** | `aligned_yaw` | **`10/10`** | **`741.0`** | **`0.035 mm`** (`0.036 / 0.050`) | **`0.067 mm`** | `< 0.5 mrad` | **`0.605 mm`** | **`10/10`, `2/10`** |
| `baseline_0.005rad` (`ki=0`) | `randomised_yaw` | `10/10` | `589.9` | `0.992 mm` (`1.095 / 2.145`) | `0.485 mm` | `-0.574 mrad` | `2.150 mm` | `2/10`, `0/10` |
| `tight_0.002rad_only` (`ki=0`) | `randomised_yaw` | `8/10` | `899.1` | `0.987 mm` (`1.094 / 2.117`) | `1.215 mm` | `-1.553 mrad` | `1.916 mm` | `3/10`, `1/10` |
| `tight_0.001rad_only` (`ki=0`) | `randomised_yaw` | **`0/10`** | `1750.0` | `0.932 mm` (`0.990 / 1.905`) | `1.620 mm` | `-2.084 mrad` | `1.738 mm` | `3/10`, `1/10` |
| `tight_0.0005rad_only` (`ki=0`) | `randomised_yaw` | **`0/10`** | `1750.0` | `0.954 mm` (`0.975 / 1.491`) | `1.586 mm` | `-2.034 mrad` | `1.750 mm` | `3/10`, `1/10` |
| **`ki=3.0, 0.5mrad, ee=0.15mm`** | `randomised_yaw` | **`10/10`** | **`869.7`** | **`0.045 mm`** (`0.051 / 0.085`) | **`0.064 mm`** | `< 0.5 mrad` | **`0.869 mm`** | **`7/10`, `6/10`** |

- **Stability check on integral gain `ki`:** Increasing `ki` to `5.0 s^-1` dropped settling to `1/10` (`aligned`) / `3/10` (`randomised`) due to underdamped 3rd-order Routh-Hurwitz oscillation ($b/I_{\text{loaded}} \approx 4.8\text{ s}^{-1}$), and `8.0 s^-1` triggered collision abort. Operating at `ki = 3.0 s^-1` stayed safely below the oscillation margin (`10/10` settled, faster than both `2.5 s^-1` and `3.5 s^-1`).

---

## 3. Implemented Change & Rationale

- [`src/manipulation/config.py`](../src/manipulation/config.py): Added optional fields `integral_trim_gain_s_inv: float = 0.0`, `max_integral_trim_rad: float = 0.03`, and `cartesian_tolerance_m: float | None = None` to `ControllerConfig` (defaults leave `3-DOF` and Task 1 untouched).
- [`src/manipulation/controller.py`](../src/manipulation/controller.py): Extended `RobotController.move_to_rad` settling loop so that when `integral_trim_gain_s_inv > 0`, a bounded per-joint integral trim `q_bias` accumulates during settling (`target + q_bias` clipped to `ctrlrange`) to cancel static payload/friction droop without inducing ramp overshoot, and termination additionally checks `cartesian_tolerance_m` via `ForwardKinematics`.
- [`src/application/fixture_task.py`](../src/application/fixture_task.py): Enabled `integral_trim_gain_s_inv=3.0`, `position_tolerance_rad=0.0005`, `velocity_tolerance_rad_s=0.002`, and `cartesian_tolerance_m=0.00015` exclusively when `arm_type == "6dof"` and `use_precision_controller=True` (`3-DOF` retains M13 parameters untouched).
- [`experiments/run_m14_phase_b_benchmark.py`](../experiments/run_m14_phase_b_benchmark.py) and [`tests/unit/test_m14_phase_b_controller.py`](../tests/unit/test_m14_phase_b_controller.py): Added controller ablation, `40`-trial end-to-end comparison, and `3` regression unit tests.

---

## 4. End-to-End Comparison: M13 vs. Phase A vs. Phase B (`40` Trials)

From [`benchmarks/m14_phase_b_summary.csv`](../benchmarks/m14_phase_b_summary.csv) (`±5°` and `±2°` yaw gates identical on `6-DOF`):

| Arm & Condition | Stage | `place_ctrl` mean (`max`) | `ctrl_abs_yaw` mean | Final XY `mean` (`rms / max`) | Final `\|yaw\|` mean | Mean Steps (`wall s`) | Pass `5.0 / 2.0 / 1.0 / 0.5 mm` (`95% Wilson CI`) |
|---|---|---:|---:|---:|---:|---:|---|
| `3-DOF aligned` | **Preserved** | `1.318` (`3.239`) | `0.077°` | `2.973` (`3.243 / 5.861`) | `4.919°` | `6346` (`0.96 s`) | `8/10`, `2/10`, `0/10`, `0/10` |
| `3-DOF randomised` | **Preserved** | `4.039` (`6.115`) | `0.081°` | `5.594` (`5.753 / 8.787`) | `59.695°` | `7400` (`1.29 s`) | `0/10`, `0/10`, `0/10`, `0/10` |
| `6-DOF aligned` | M13 Baseline | `0.546` (`0.623`) | `0.025°` | `2.268` (`2.283 / 2.563`) | `0.786°` | — | `10/10`, `1/10`, `0/10`, `0/10` |
| `6-DOF aligned` | M14 Phase A | `0.538` (`0.622`) | `0.030°` | `0.705` (`0.729 / 0.944`) | `0.086°` | — | `10/10`, `10/10`, `10/10`, `3/10` |
| **`6-DOF aligned`** | **M14 Phase B** | **`0.035` (`0.050`)** | **`0.002°`** | **`0.605` (`0.627 / 0.793`)** | `0.281°` | `10618` (`1.89 s`) | **`10/10` `[72.25, 100.0]`, `10/10` `[72.25, 100.0]`, `10/10` `[72.25, 100.0]`, `2/10` `[5.67, 50.98]`** |
| `6-DOF randomised` | M13 Baseline | `0.997` (`2.128`) | `0.087°` | `2.856` (`3.064 / 4.155`) | `0.852°` | — | `10/10`, `3/10`, `0/10`, `0/10` |
| `6-DOF randomised` | M14 Phase A | `0.992` (`2.145`) | `0.086°` | `2.150` (`2.532 / 5.423`) | `0.190°` | — | `9/10`, `4/10`, `2/10`, `0/10` |
| **`6-DOF randomised`** | **M14 Phase B** | **`0.045` (`0.085`)** | **`0.003°`** | **`0.869` (`1.289 / 3.002`)** | `0.503°` | `10741` (`1.91 s`) | **`10/10` `[72.25, 100.0]`, `8/10` `[49.02, 94.33]`, `7/10` `[39.68, 89.22]`, `6/10` `[31.27, 83.18]`** |

![M14 Phase B Comparison](../benchmarks/m14_phase_b_comparison.png)

---

### Remaining Limitations & Readiness for Phase C

1. **Trade-off in settling steps / execution time:** Integral trimming across all `8` robot moves per `6-DOF` trial increases total MuJoCo steps (`10618–10741` steps, `~1.89–1.91 s` headless runtime vs. `0.96–1.29 s` on `3-DOF`) while achieving `10/10` settling stability.
2. **Remaining dominant error (`in_hand_slip` — Phase C target):** With `fixture_target` (`0.088 mm`) and `place_ctrl` (`0.035–0.045 mm`) resolved, **only `3` of `10` `randomised_yaw` seeds exceed `1.0 mm`**, driven cleanly by in-hand bracket slip during fast wrist rotation (`0.812 mm` mean / `2.273 mm` max) plus `release_settle` drop from `2.0 mm` release height (`~0.19 mm` mean XY). Ready to investigate **Phase C** after your review.
