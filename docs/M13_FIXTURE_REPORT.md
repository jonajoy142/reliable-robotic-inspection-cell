# M13 Precision Fixture Task & 3-DOF vs. 6-DOF Reachability Gate Report

**Domain:** MuJoCo simulation only (`dt = 0.002 s`, `noslip_iterations = 5`). No physical robot validation exists yet.

---

## 1. Engineering Problem & Experimental Motivation

Previous milestones (`M1–M12.2`) sorted 6 parts into `15 cm x 27 cm` bins (`±35 mm` planar clearance), where centimetres of localisation offset, gripper tilt, and frame mismatch were absorbed without failure. Precision assembly requires predicting and verifying placement in millimetres (`mm`) and degrees (`deg`) within an explicit fixture coordinate frame.

Rather than assuming a 6-DOF manipulator is unconditionally better than the existing 3-DOF + yaw arm, `M13` models an identical bracket, fixture pocket, and reference fiducial across both kinematics (`simulation/models/fixture_task_3dof.xml` vs. `simulation/models/fixture_task_6dof.xml`) and evaluates them on:
1. Full 6D pose workspace reachability, tool verticality, wrist singularities, and collision clearance (`experiments/evaluate_6dof_workspace.py`).
2. Head-to-head camera-only pick-and-place into a physical `±5.0 mm` guide-rail fixture across `10` seeds under both **`aligned_yaw`** (best-case 3-DOF layout) and **`randomised_yaw`** (`U(-135°, +135°)`), sweeping verification tolerances across `[5.0, 2.0, 1.0, 0.5] mm` (`experiments/run_m13_fixture_experiments.py`).

---

## 2. Geometry & Five Coordinate Frames (`src/perception/frames.py`)

All M13 world elements live in the shared include [`simulation/models/fixture_world_common.xml`](../simulation/models/fixture_world_common.xml):
- **`machined_bracket`:** `44 mm x 36 mm x 32 mm` upright copper body (`bracket_body_geom`), asymmetric `+X` alignment key (`+18` to `+30 mm`, `16 mm` wide), and blue `+X` directional datum dot (`bracket_datum_dot`), mass `0.085 kg`, resting at `Z = 0.366 m` on `table_top` (`Z = 0.350 m`).
- **`assembly_fixture`:** Placed at `(0.480, 0.240, 0.350) m`, `yaw = 0.0°`, surrounded by `10 mm`-tall locating rails leaving a `±5.0 mm` physical clearance pocket around the bracket + keyway.
- **`reference_marker`:** Rigidly attached at `(-0.110, 0.0, 0.001) m` in the `fixture` frame (world `(0.370, 0.240, 0.351) m`), featuring white plate + asymmetric green orientation pads (`marker_dir_pad` on `+X`, `marker_corner_pad` at `(-0.012, +0.012)`).

Five explicit rigid frames are formalized via `TransformSE3` and `InspectionFrameTree`:
1. `robot_base` (world origin `(-0.100, 0.0, 0.180) m`)
2. `camera` (`overhead_rgbd_camera`, OpenCV optical frame converted from MuJoCo camera extrinsics)
3. `fixture` (`assembly_fixture`, nominal `T_world_fixture` target origin)
4. `component` (`machined_bracket`, actual placement evaluated against target `[0, 0, 0.016] m`, `yaw = 0°` in `fixture`)
5. `reference_marker` (`T_fixture_marker` rigid offset resolved visually via `fixture_from_camera_marker(T_camera_marker)`)

---

## 3. Workspace, Singularities & 6-DOF IK Verification

6-DOF forward/pose kinematics and damped least-squares pose IK (`PoseInverseKinematicsSolver` in [`src/manipulation/kinematics.py`](../src/manipulation/kinematics.py)) were evaluated across `5 x 7 x 7 = 245` `(X, Y, yaw)` targets (`X in [0.34, 0.62] m`, `Y in [-0.22, 0.26] m`, `Z = 0.374 m`, `yaw in [-135°, +135°]`) in [`benchmarks/m13_workspace_comparison.json`](../benchmarks/m13_workspace_comparison.json):

| Metric (`245` queries) | `arm_3dof` | `arm_6dof` |
|---|---:|---:|
| Position reachable (`<= 1.0 mm`) | `245 / 245` (`100.0%`) | `245 / 245` (`100.0%`) |
| Full 6D pose reachable (`<= 1.0 mm`, `<= 1.0°`) | **`0 / 245` (`0.0%`)** | **`245 / 245` (`100.0%`)** |
| Collision-free full 6D poses (`95% Wilson CI`) | `0 / 245` (`0.0% [0.0%, 1.544%]`) | `239 / 245` (`97.551% [94.761%, 98.873%]`) |
| Mean / max tool vertical tilt away from `-Z` | `29.254°` / `53.464°` | `0.073°` / `0.500°` |
| Minimum / median `sigma_min(J)` | `0.28529` / `0.30974` (`3x3`) | `0.05825` / `0.19775` (`6x6`) |

Probing the 6-DOF wrist singularity (`wrist_pitch_joint = 0°` in `tests/unit/test_m13_6dof_kinematics_and_frames.py`) collapses `sigma_min(J_6x6)` from `> 0.1` to `0.0` due to collinear `wrist_roll` and `wrist_yaw` `(1, 0, 0)` axes; vertical top-down tabletop picks keep `wrist_pitch` in `36°–65°`, preserving full rank (`sigma_min >= 0.05825`).

---

## 4. Closed-Loop Fixture Placement Results (`40` MuJoCo Trials, `10` Seeds)

Using purely camera-derived RGB-D poses (`include_segmentation=False`, `BracketLocaliser` mean error `0.388–0.409 mm` XY and `0.416°–1.099°` yaw), both arms executed identical `grasp_z_offset_m = 0.012 m` and `place_clearance_m = 0.002 m` trajectories across seeds `[7, 17, 27, 37, 47, 57, 67, 77, 87, 97]`. Exact counts from [`benchmarks/m13_fixture_summary.csv`](../benchmarks/m13_fixture_summary.csv) and [`benchmarks/m13_fixture_results.json`](../benchmarks/m13_fixture_results.json):

| Arm & Condition (`N=10` each) | Mean XY ± std (`mm`) | Mean \|Yaw\| / Max (`deg`) | Mean Tilt (`deg`) | `5.0 mm` Pass (`95% Wilson CI`) | `2.0 mm` Pass | `1.0 mm` Pass | `0.5 mm` Pass |
|---|---:|---:|---:|---|---|---|---|
| `3dof` (`aligned_yaw`) | `2.973 ± 1.293` | `4.919° / 21.419°` | `1.919°` | `8/10` (`80.0% [49.02%, 94.33%]`) | `2/10` (`20.0%`) | `0/10` | `0/10` |
| `6dof` (`aligned_yaw`) | `2.268 ± 0.258` | `0.786° / 0.852°` | `0.072°` | **`10/10` (`100.0% [72.25%, 100.0%]`)** | `1/10` (`10.0%`) | `0/10` | `0/10` |
| `3dof` (`randomised_yaw`) | `5.594 ± 1.341` | `59.695° / 120.701°` | `3.953°` | **`0/10` (`0.0% [0.00%, 27.75%]`)** | `0/10` | `0/10` | `0/10` |
| `6dof` (`randomised_yaw`) | `2.856 ± 1.111` | `0.852° / 1.104°` | `0.072°` | **`10/10` (`100.0% [72.25%, 100.0%]`)** | `3/10` (`30.0%`) | `0/10` | `0/10` |

![M13 3-DOF vs 6-DOF Fixture Comparison](../benchmarks/m13_fixture_comparison.png)

---

## 5. Arm Reachability Gate Decision & Remaining M14 Motivation

- **Gate Decision — Upgrade to `6-DOF` (`arm_6dof`) for `M14–M18` Fixture Work:** The 3-DOF + yaw arm fails both the geometric workspace check (`0/245` full 6D poses, `29.25°` mean tilt) and the `randomised_yaw` fixture task (`0/10`, `[0.00%, 27.75%]` CI, `59.7°` mean yaw error). Even under pre-aligned `aligned_yaw` layout, `3-DOF` fails `2/10` trials where tilted fingers twist the bracket onto the rails (`21.4°` max yaw error). The existing `3-DOF` scene (`simulation/models/inspection_cell.xml`) is retained intact for `M1–M12.2` sorting regression tests.
- **Why `6-DOF` Saturates at `2.2–2.9 mm` (`0/10` at `<= 1.0 mm`):** Three uncalibrated error terms remain in simulation: (`1`) camera `reference_marker` yaw residual (`~0.4–1.1°` over the `110 mm` marker-to-fixture lever arm = `~0.8–2.1 mm`), (`2`) pad compliance / micro-slip during `wrist_yaw` slew in `randomised_yaw` (`std = 1.111 mm` vs. `0.258 mm` in `aligned_yaw`), and (`3`) uncompensated `0.085 kg` payload sag across shoulder/elbow position controllers. Quantifying and calibrating these error budget terms is the direct focus of **`M14`**.
