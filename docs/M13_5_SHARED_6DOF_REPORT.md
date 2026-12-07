# M13.5 Shared 6-DOF Platform Unification Report

**Domain:** MuJoCo simulation only (`dt = 0.002 s`, `noslip_iterations = 5`). No physical robot validation exists yet.

---

## 1. Architecture Summary

M13.5 consolidates both simulation applications onto **one identical shared 6-DOF robot model** ([`simulation/models/robot_6dof_arm.xml`](../simulation/models/robot_6dof_arm.xml)) while preserving the original 3-DOF cells and configs untouched as historical comparison baselines:

- **Shared 6-DOF robot include ([`robot_6dof_arm.xml`](../simulation/models/robot_6dof_arm.xml)):** Top-level `<mujocoinclude>` containing `robot_base -> yaw_turret -> upper_arm -> forearm -> wrist_roll -> wrist_pitch -> gripper_base -> left_finger/right_finger`, `tool_tip` site, `gripper_tendon`, equality constraint, and all `7` position actuators (`kp = [160, 220, 160, 100, 120, 100, 1400]`, gripper `forcerange = [-60, 60] N`, `max_width = 0.090 m`).
- **Task 1 — AI Defect Inspection & Sorting:** [`sorting_task_6dof.xml`](../simulation/models/sorting_task_6dof.xml) (`sorting_world_common.xml` + `robot_6dof_arm.xml`) configured via [`config/sorting_6dof.yaml`](../config/sorting_6dof.yaml), executed by [`ReliableInspectionRunner(config_path=...)`](../src/application/inspection_cell.py). Original 3-DOF [`inspection_cell.xml`](../simulation/models/inspection_cell.xml) and [`config/simulation.yaml`](../config/simulation.yaml) remain unchanged and remain the `--arm 3dof` CLI default.
- **Task 2 — Precision Fixture Placement:** [`fixture_task_6dof.xml`](../simulation/models/fixture_task_6dof.xml) (`fixture_world_common.xml` + `robot_6dof_arm.xml`) configured via [`config/fixture_m13.yaml`](../config/fixture_m13.yaml), executed by [`FixtureTaskCell`](../src/application/fixture_task.py). Original 3-DOF [`fixture_task_3dof.xml`](../simulation/models/fixture_task_3dof.xml) remains unchanged.
- **Shared Kinematics & Control Stack:** No control stack was duplicated. `ForwardKinematics`, `PoseInverseKinematicsSolver`, `RobotController`, `GripperController`, `CollisionChecker`, `GraspVerifier`, `PlacementVerifier`, and `RGBDCamera` run both tasks directly.
- **Gripper Compatibility:** Physical gripper stroke (`0.0–0.090 m`) accommodates all six Task 1 parts (`width_m <= 0.040 m`, max diagonal `0.064 m < open_width_m = 0.080 m`) and the M13 bracket (`0.036 m < 0.072 m`).

---

## 2. Full 6D Pose IK, Dynamic Obstacle Checking & Placement Control

In [`src/manipulation/kinematics.py`](../src/manipulation/kinematics.py), [`src/manipulation/collision_checker.py`](../src/manipulation/collision_checker.py), and [`src/manipulation/pick_and_place.py`](../src/manipulation/pick_and_place.py):

1. **Full 6D Pose IK & Orientation Relaxation:** Whenever `pose_ik_solver` is supplied (`6-DOF`), `_solve_valid_ee_target` evaluates full 6D pose IK (`PoseInverseKinematicsSolver`) with a strictly vertical gripper (`tilt = 0.0°`) first across candidate wrist yaws (`radial_yaw`, then orthogonal `90°` and `0°` when obstacle avoidance is active). Only if every vertical orientation fails convergence, joint limits, or collision checks does it test ascending outward pitch relaxations (`10°, 20°, 30°, 40°, 50°`)—never falling back to unconstrained position-only IK. If no valid pose exists, it reports `6D pose IK unreachable`. Every step logs `pose_relaxation_used`, `max_tilt_deg`, and per-stage `pose_relaxation_events` to `InspectionRecord` ([`src/inspection/record.py`](../src/inspection/record.py)).
2. **Close-Range Arm Seed Expansion:** Added elbow-folded fallback `(-1.20, 2.05) rad` to `PoseInverseKinematicsSolver._ARM_FALLBACKS`, improving close-range reachability near inner bin skirts without altering physical joint limits (`elbow <= +135°`).
3. **Dynamic Obstacle & Carried-Part Collision Checking:** `CollisionChecker.check_configuration` accepts `reference_data`, `obstacle_geoms`, and `carried_geom`. Rather than resetting MuJoCo state to MJCF home positions (`mj_resetData`), it preserves live world poses of all previously placed parts (`obstacle_geoms`), attaches the held object rigidly in the live `tool_tip` `SE(3)` frame (`carried_geom`), and checks robot links against dynamic obstacles plus carried part against obstacles, bin walls, and excessive `table_top` penetration via `mj_geomDistance`. This is enabled on `6-DOF` sorting (`check_dynamic_obstacles=(fk.num_joints >= 6)` in [`src/application/inspection_cell.py`](../src/application/inspection_cell.py)) while keeping 3-DOF sorting untouched.
4. **Root Cause & Resolution of Pre-Fix Crowded-Bin Failures:** Reproducing the `5` pre-fix failures on `nominal_randomised` (`seeds 7, 17, 37, 47, 77`) showed three interacting causes: (a) static-only collision checking ignored already-placed neighbors inside `60 mm`-spaced Y slots, causing `left_finger_pad <-> neighbor` or `held_part <-> neighbor` contacts during `PLACE_DESCEND` (`seeds 7, 17, 47`); (b) opening jaws to full `open_width_m = 0.080 m` (`112 mm` outer span) when rotated `yaw = 90°` across the `130 mm` bin width clipped `pass_bin_right`/`defect_bin_right` during `RETREAT` (`seeds 37, 77`); and (c) trying high pitch tilts (`20°–40°`) at default radial yaw before orthogonal `0°`-tilt yaws + small `(x, y)` bin micro-shifts (`±10..25 mm`) swung the carried part into neighbors or past the `0.035 m` XY drop tolerance (`seed 7`).
   - `_resolve_collision_free_placement` now evaluates strict `tilt = 0.0°` across all candidate yaws `(radial, 90°, 0°)`, clearances `(6 mm, 2 mm, 0.5 mm)`, alternate slots, and bounded X/Y micro-shifts before permitting `<= 20°` placement tilt, validates `release_width_m` at the bottom waypoint, and bounds in-bin jaw opening (`min(open_width_m, max(holding_w, spec.width_m) + 0.016 m)`).

---

## 3. Pre- vs. Post-Extraction & Automated Verification

- **Compiled MuJoCo Model Parity:** Extracted compiled model fields (`nq=15, nv=14, njnt=9, nu=7, nbody=14, ngeom=32`, joint names/ranges, actuator gains, body positions) of `fixture_task_6dof.xml` matched the pre-extraction inline XML snapshot identically.
- **Workspace & Singularity Parity:** Re-running [`experiments/evaluate_6dof_workspace.py`](../experiments/evaluate_6dof_workspace.py) after all edits produced identical M13 metrics (`245/245` full 6D poses, `239/245` collision-free `[94.761%, 98.873%]`, `0.073°` mean vertical tilt, `sv_min = 0.0` wrist singularity probe).
- **Automated Tests:** All **`84` tests** pass (`55` unit, `23` integration, `6` system; macOS offscreen `RGBDCamera` tests require an active OpenGL/CGL context), including `4` shared-platform checks in [`tests/integration/test_shared_6dof_platform.py`](../tests/integration/test_shared_6dof_platform.py) and `4` dynamic-collision / zero-tilt crowded-bin placement tests in [`tests/unit/test_m13_5_dynamic_collision.py`](../tests/unit/test_m13_5_dynamic_collision.py).

---

## 4. Task 1 Benchmark Comparison: Pre-Fix vs. Post-Fix `6-DOF` and `3-DOF` Baseline (`10` Seeds, `140` Trials)

Exact counts comparing [`benchmarks/task1_6dof_reliability_summary.csv`](../benchmarks/task1_6dof_reliability_summary.csv) (post-fix `6-DOF`) against pre-fix `6-DOF` and the unchanged [`benchmarks/reliability_summary.csv`](../benchmarks/reliability_summary.csv) (`3-DOF` baseline), with `95%` Wilson CIs computed by [`tools/wilson_ci.py`](../tools/wilson_ci.py):

| Scenario | Mode | `3-DOF` Baseline (`95% CI`) | `6-DOF` Pre-Fix (`95% CI`) | `6-DOF` Post-Fix (`95% CI`) | Post-Fix Relaxed Parts / Unreachable |
|---|---|---:|---:|---:|---:|
| `nominal_randomised` | `baseline` | `59/60` (`98.333% [91.15%, 99.71%]`) | `54/60` (`90.000% [79.85%, 95.34%]`) | **`57/60`** (`95.000% [86.30%, 98.29%]`) | `14` (`max 20°`) / `2` |
| `nominal_randomised` | `proposed` | `60/60` (`100.000% [93.98%, 100.0%]`) | `55/60` (`91.667% [81.93%, 96.39%]`) | **`60/60`** (`100.000% [93.98%, 100.0%]`) | `14` (`max 20°`) / `0` |
| `false_positive_bin` | `baseline` | `48/60` (`80.000% [68.22%, 88.17%]`) | `47/60` (`78.333% [66.38%, 86.88%]`) | **`48/60`** (`80.000% [68.22%, 88.17%]`) | `11` (`max 20°`) / `4` |
| `false_positive_bin` | `proposed` | `60/60` (`100.000% [93.98%, 100.0%]`) | `55/60` (`91.667% [81.93%, 96.39%]`) | **`60/60`** (`100.000% [93.98%, 100.0%]`) | `14` (`max 20°`) / `0` |
| `missed_detection` | `baseline` | `49/60` (`81.667% [70.08%, 89.44%]`) | `46/60` (`76.667% [64.56%, 85.56%]`) | **`49/60`** (`81.667% [70.08%, 89.44%]`) | `14` (`max 20°`) / `1` |
| `missed_detection` | `proposed` | `60/60` (`100.000% [93.98%, 100.0%]`) | `56/60` (`93.333% [84.08%, 97.38%]`) | **`60/60`** (`100.000% [93.98%, 100.0%]`) | `14` (`max 20°`) / `0` |
| `localisation_offset` | `baseline` | `0/10` (`0.000% [0.00%, 27.75%]`) | `0/10` (`0.000% [0.00%, 27.75%]`) | **`0/10`** (`0.000% [0.00%, 27.75%]`) | `3` (`max 20°`) / `0` |
| `localisation_offset` | `proposed` | `10/10` (`100.000% [72.25%, 100.0%]`) | `10/10` (`100.000% [72.25%, 100.0%]`) | **`10/10`** (`100.000% [72.25%, 100.0%]`) | `3` (`max 10°`) / `0` |
| `low_friction_slip` | `baseline` | `0/10` (`0.000% [0.00%, 27.75%]`) | `0/10` (`0.000% [0.00%, 27.75%]`) | **`0/10`** (`0.000% [0.00%, 27.75%]`) | `0` / `0` |
| `low_friction_slip` | `proposed` | `6/10` (`60.000% [31.27%, 83.18%]`) | `6/10` (`60.000% [31.27%, 83.18%]`) | **`7/10`** (`70.000% [39.68%, 89.22%]`) | `1` (`10°`) / `1` |
| `persistent_missed_grasp` | `baseline` | `0/10` (`0.000% [0.00%, 27.75%]`) | `0/10` (`0.000% [0.00%, 27.75%]`) | **`0/10`** (`0.000% [0.00%, 27.75%]`) | `2` (`max 20°`) / `0` |
| `persistent_missed_grasp` | `proposed` | `0/10` (`0.000% [0.00%, 27.75%]`) | `0/10` (`0.000% [0.00%, 27.75%]`) | **`0/10`** (`0.000% [0.00%, 27.75%]`) | `2` (`max 20°`) / `0` |
| `uncertain_glare` | `baseline` | `10/10` (`100.000% [72.25%, 100.0%]`) | `10/10` (`100.000% [72.25%, 100.0%]`) | **`9/10`** (`90.000% [59.59%, 98.21%]`) | `4` (`max 20°`) / `1` |
| `uncertain_glare` | `proposed` | `10/10` (`100.000% [72.25%, 100.0%]`) | `10/10` (`100.000% [72.25%, 100.0%]`) | **`10/10`** (`100.000% [72.25%, 100.0%]`) | `4` (`max 20°`) / `0` |

![Task 1 6-DOF Reliability Comparison](../benchmarks/task1_6dof_reliability_comparison.png)

### Orientation-Relaxation Telemetry Audit & Remaining Limitations

1. **`proposed` multi-part & single-part sorting (`60/60`, `60/60`, `60/60`, `10/10`, `10/10`):** Dynamic obstacle + carried-part checking raised `nominal_randomised`, `false_positive_bin`, and `missed_detection` in `proposed` mode to **`60/60` (`100.000% [93.983%, 100.000%]`)**, matching the 3-DOF baseline across all 10 seeds with **`0` unreachable `proposed` steps** in every nominal/perception/quarantine condition and **`0` false `PASS` routes** on `UNCERTAIN`.
2. **Stage-by-stage relaxation validity:** Across all `70` post-fix `proposed` trials, `10°–20°` wrist pitch relaxation occurred primarily during outer-table pick stages (`APPROACH`: `51` events, `LIFT`: `46` events, `DESCEND_TO_GRASP`: `28` events). Placement relaxations occurred only at outer-bin targets (`4` parts: `seed=57` `det_05_small_block` / `det_04_small_block` at `20°` and `seed=67` `det_01_block` in `uncertain_glare` at `10°`), where `PlacementVerifier` verified clean support placement on all `4` trials.
3. **`low_friction_slip` (`7/10` proposed, up from `6/10`):** Seven trials recovered cleanly (`100%` of recoverable drops); the remaining `3` failures halted via `FAILED_SAFE_STOP` for genuine physical limits: `seed=7` slipped onto the inner bin skirt (`[0.1962, -0.0135, 0.387]`, `r = 0.296 m`, inside vertical elbow `+135°` boundary, reported explicitly as `6D pose IK unreachable`), while `seeds 47` and `97` bounced off the table (`dist_to_tip = 0.901 m` and `0.760 m`).
4. **`baseline` mode differences (`57/60`, `48/60`, `49/60`, `9/10`):** With recovery and adaptive placement disabled in `baseline` mode (`nominal_randomised`: `seeds 37, 47, 77`; `uncertain_glare`: `seed=67`), active dynamic `CollisionChecker` guards intentionally aborted unsafe `PLACE_DESCEND` trajectories (`table_top<->part_block_geom` or `part_block_2_geom<->left_finger_pad` overlap across `0°..20°` tilt caps) instead of forcing unguarded colliding drops.
