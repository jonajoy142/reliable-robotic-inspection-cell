# M14 Phase A Report — Improved Fixture Reference Marker Estimation

**Scope:** **Phase A ONLY** (reference-marker pose estimation in simulation, `dt = 0.002 s`). Controller (`RobotController`), IK solvers, wrist trajectory timing, MuJoCo XMLs, `config/fixture_m13.yaml`, historical M13 artifacts (`benchmarks/m13_fixture_*`), M14 Phase 1 error-budget artifacts (`benchmarks/m14_baseline_error_budget.*`), and the `3-DOF` comparison baseline were preserved untouched.

---

## 1. Root Cause of `1.661 mm` Baseline Fixture Target Error

- Inspection of [`simulation/models/fixture_world_common.xml`](../simulation/models/fixture_world_common.xml) and [`src/perception/bracket_localisation.py`](../src/perception/bracket_localisation.py) showed that the baseline `estimate_marker_pose` computed orientation strictly from `atan2(dir_pad_xy - est_xy)` — a **`14 mm` baseline vector** across binary-thresholded `640×480` pixels (`2.23 mm/pixel` on the table surface).
- A `0.19 mm` lateral discretization residual across that `14 mm` vector caused a **`0.778°`** yaw bias at `fixture_yaw = 0°` (and `1.309°` mean / `2.873°` max across rotated marker poses).
- Because `reference_marker` is rigidly mounted at `marker_offset_in_fixture_m = [-0.110, 0.0, 0.001]` (`110 mm` away), `fixture_from_camera_marker` amplifies marker yaw error by `110 mm * sin(0.778°) = 1.494 mm`, producing the constant `[+0.365, -1.621] mm` (`1.661 mm`) fixture-target error on every trial.

---

## 2. Phase A Change & Engineering Rationale

- **Modified files:**
  1. [`src/perception/bracket_localisation.py`](../src/perception/bracket_localisation.py): Added `refine_marker_se2: bool = True` and `_refine_marker_pose_se2` to `BracketLocaliser.estimate_marker_pose`. Keeping **zero access to MuJoCo ground-truth poses**, `_refine_marker_pose_se2` performs continuous subpixel planar SE(2) damped Gauss-Newton alignment (15 iterations max, pure NumPy, with bounded `15 mm` / `15°` deviation guards) across the full `~60×60 mm` fiducial crop (`marker_plate`, North/South dark borders at `±26 mm`, `+X` `dir_pad`, and `corner_pad`) using camera-ray intersection onto the median observed white-plate surface plane `z_surf`. Intersecting rays with the aggregate median surface plane eliminates per-pixel depth noise magnification while using subpixel anti-aliased edge luminance and green-pad contrast across all `~800` crop pixels.
  2. [`src/application/fixture_task.py`](../src/application/fixture_task.py): Instantiated `BracketLocaliser(..., refine_marker_se2=(self.arm_type == "6dof"))` so the `3-DOF` baseline remains bit-for-bit identical to M13 while `6-DOF` uses Phase A refinement.
  3. [`experiments/run_m14_phase_a_benchmark.py`](../experiments/run_m14_phase_a_benchmark.py) and [`tests/unit/test_m14_phase_a_marker.py`](../tests/unit/test_m14_phase_a_marker.py): Added standalone sensitivity benchmark (`5` yaws × `2` resolutions × `2` noise levels), `40`-trial instrumented comparison, and `3` regression tests.

---

## 3. Marker Sensitivity Evaluation (`5` Yaws: `[-135°, -47°, 0°, 23°, 115°]`)

From [`benchmarks/m14_phase_a_results.json`](../benchmarks/m14_phase_a_results.json) (noting zero extrinsic frame mismatch: `extrinsic_tree_consistency_mm = 0.000`):

| Resolution | Noise Condition | Method | Marker XY mean (max) | Marker `\|Yaw\|` mean (max) | Fixture Target XY mean (max) |
|---|---|---|---:|---:|---:|
| `640×480` | Clean | `baseline` | `0.324 mm` (`0.455`) | `1.309°` (`2.873°`) | `2.329 mm` (`5.064 mm`) |
| `640×480` | Clean | **`phase_a_se2`** | **`0.122 mm`** (`0.226`) | **`0.045°`** (`0.093°`) | **`0.186 mm`** (`0.251 mm`) |
| `640×480` | `depth 3 mm + rgb 8` | `baseline` | `0.375 mm` (`0.509`) | `1.067°` (`2.020°`) | `1.981 mm` (`3.776 mm`) |
| `640×480` | `depth 3 mm + rgb 8` | **`phase_a_se2`** | **`0.162 mm`** (`0.208`) | **`0.077°`** (`0.243°`) | **`0.259 mm`** (`0.653 mm`) |
| `1280×960` | Clean | `baseline` | `0.184 mm` (`0.370`) | `0.710°` (`2.008°`) | `1.280 mm` (`3.486 mm`) |
| `1280×960` | Clean | **`phase_a_se2`** | **`0.112 mm`** (`0.159`) | **`0.038°`** (`0.058°`) | **`0.136 mm`** (`0.214 mm`) |
| `1280×960` | `depth 3 mm + rgb 8` | `baseline` | `0.227 mm` (`0.332`) | `0.636°` (`1.292°`) | `1.099 mm` (`2.279 mm`) |
| `1280×960` | `depth 3 mm + rgb 8` | **`phase_a_se2`** | **`0.112 mm`** (`0.167`) | **`0.040°`** (`0.061°`) | **`0.134 mm`** (`0.238 mm`) |

Phase A reduced marker yaw error **`29×` cleanly on existing `640×480` frames** (`1.309° -> 0.045°`) without requiring a camera resolution change (`1280×960` reduces noise variance marginally further from `0.259 mm` to `0.134 mm` under `3 mm` depth noise).

---

## 4. End-to-End Fixture Benchmark (`40` Trials, Seeds `[7..97]`)

From [`benchmarks/m14_phase_a_summary.csv`](../benchmarks/m14_phase_a_summary.csv) and [`benchmarks/m14_phase_a_results.json`](../benchmarks/m14_phase_a_results.json):

### A. Before vs. After Component Breakdown & Final Error

| Arm & Condition | Phase | `fixture_target` (`mean / yaw`) | Final XY `mean` (`std / rms / max`) | Final `\|yaw\|` `mean` | Pass `5.0 / 2.0 / 1.0 / 0.5 mm` (`95% Wilson CI`) |
|---|---|---:|---:|---:|---|
| `3-DOF aligned_yaw` | **Preserved** | `1.661 mm` (`0.778°`) | `2.973 mm` (`1.293 / 3.243 / 5.861`) | `4.919°` | `8/10` `[49.0, 94.3]`, `2/10`, `0/10`, `0/10` |
| `3-DOF randomised_yaw` | **Preserved** | `1.661 mm` (`0.778°`) | `5.594 mm` (`1.341 / 5.753 / 8.787`) | `59.695°` | `0/10` `[0.0, 27.8]`, `0/10`, `0/10`, `0/10` |
| `6-DOF aligned_yaw` | M13 / Phase 1 | `1.661 mm` (`0.778°`) | `2.268 mm` (`0.258 / 2.283 / 2.563`) | `0.786°` | `10/10`, `1/10`, `0/10`, `0/10` |
| **`6-DOF aligned_yaw`** | **Phase A** | **`0.088 mm`** (`0.005°`) | **`0.705 mm`** (`0.183 / 0.729 / 0.944`) | **`0.086°`** | **`10/10` `[72.25, 100.0]`, `10/10` `[72.25, 100.0]`, `10/10` `[72.25, 100.0]`, `3/10` `[10.78, 60.32]`** |
| `6-DOF randomised_yaw` | M13 / Phase 1 | `1.661 mm` (`0.778°`) | `2.856 mm` (`1.111 / 3.064 / 4.155`) | `0.852°` | `10/10`, `3/10`, `0/10`, `0/10` |
| **`6-DOF randomised_yaw`** | **Phase A** | **`0.088 mm`** (`0.005°`) | **`2.150 mm`** (`1.336 / 2.532 / 5.423`) | **`0.190°`** | **`9/10` `[59.58, 98.21]`, `4/10` `[16.82, 68.73]`, `2/10` `[5.67, 50.98]`, `0/10` `[0.0, 27.75]`** |

![M14 Phase A Comparison](../benchmarks/m14_phase_a_comparison.png)

### B. Findings & Remaining Limitations After Phase A

1. **`6-DOF aligned_yaw` reached `10/10` at `1.0 mm` (`0.705 mm` mean XY, `0.086°` mean yaw, `3/10` at `0.5 mm`):** Removing the `1.661 mm` marker chain floor exposed `place_ctrl` (`0.538 mm`), `pick_and_grasp` (`0.293 mm`), `in_hand_slip` (`0.287 mm`), and `release_settle` (`0.115 mm`) as the sole remaining sub-millimetre residuals.
2. **Important finding on `6-DOF randomised_yaw` (`seed=57` `5.423 mm`, `9/10` at `5.0 mm`):** Removing the systematic `-1.621 mm` Y marker bias improved small-yaw seeds immediately (`seed=67`: `0.529 mm`, `seed=47`: `0.817 mm`, `seed=97`: `1.037 mm`; `1.0 mm` pass count increased `0/10 -> 2/10`), **and eliminated accidental bias cancellation on `seed=57` (`yaw_in = 92.1°`)**. Previously on `seed=57`, the `-1.621 mm` Y marker bias partly canceled `+2.03 mm` of `place_ctrl` Y lag (`4.155 mm` observed). With accurate fixture targeting (`0.088 mm`), `seed=57`'s true downstream controller (`place_ctrl = [-0.69, +2.03] mm`) + wrist-rotation slip (`in_hand_slip = [-2.78, +0.69] mm`) stack constructively to `5.423 mm`.
3. **Clear readiness gate for Phase B / Phase C:** Fixture reference estimation is no longer the limiting source (`0.088 mm` XY / `0.005°` yaw). Remaining `randomised_yaw` failures above `1.0 mm` are dominated cleanly by **`place_ctrl` (`0.992 mm` mean / `2.145 mm` max — Phase B target)** and **wrist-yaw `in_hand_slip` (`0.836 mm` mean / `2.868 mm` max — Phase C target)**. Phase B and Phase C have not been modified yet pending review of Phase A.
