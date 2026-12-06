# Complete System Architecture, Reliability Engineering & Debugging Guide

**Project:** Reliable Vision-Guided Robotic Inspection and Manipulation Cell  
**Simulator:** MuJoCo (`simulation/models/inspection_cell.xml`) | **Hardware Target:** Apple Silicon M4 (`16 GB` Unified Memory, `mps` GPU) | **Automated Tests:** `65` passing (`tests/`)

> **How to read this document:** Every section starts in **plain, everyday language** so you can understand the intuition and explain it confidently to anyone, followed immediately by the **exact engineering math, thresholds, file paths, and code details** needed to defend it to a senior robotics engineer.

---

## Table of Contents
1. [What Problem We Are Solving (And Why Commands Lie)](#1-what-problem-we-are-solving-and-why-commands-lie)
2. [Physical Robot Cell & Coordinate Geometry](#2-physical-robot-cell--coordinate-geometry)
3. [Complete End-to-End Walkthrough (From Camera Glance to Verified Bin Drop)](#3-complete-end-to-end-walkthrough)
4. [Complete Codebase Reference (`src/`, `config/`, `scripts/`, `experiments/`, `tests/`)](#4-complete-codebase-reference)
5. [Reliability Testing & Fault-Injection Deep Dive (M10, M11, M12)](#5-reliability-testing--fault-injection-deep-dive)
6. [Measured Simulation Results (To 3 Decimal Places)](#6-measured-simulation-results)
7. [Real-World Bugs Discovered & How We Fixed Them](#7-real-world-bugs-discovered--how-we-fixed-them)
8. [Exact Commands to Run Every Demo, Test & Benchmark](#8-exact-commands-to-run-every-demo-test--benchmark)
9. [Senior Robotics Engineer Q&A & Interview Defense](#9-senior-robotics-engineer-qa--interview-defense)
10. [Honest Scope, Simulation Assumptions & Limitations](#10-honest-scope-simulation-assumptions--limitations)

---

## 1. What Problem We Are Solving (And Why Commands Lie)

### Plain-Language Intuition
Imagine telling a blindfolded robot arm: *"Move to `(0.520, 0.050)`, close your fingers, carry the block to the green bin, and open your fingers."*
Most simple scripts look at the motor controller and say: *"The motors reached the target angle! Task succeeded!"*

**Why that fails in the real world:**
- If the camera saw a red stripe on a **sorting bin wall** instead of a table part, the robot happily walks over and smashes into the bin.
- If the camera's `(X, Y)` estimate drifted by `7 cm`, the fingers close cleanly on **empty air** (`width = 0.000 m`), lift nothing, transport nothing, open over the bin, and falsely declare *"Success!"*.
- If a gripper pad is oily (`low friction`), the part slips out during lift—and the robot keeps carrying thin air to the bin.
- If a defect detector only learned straight centre cracks on red cubes, an off-centre crack on a blue cylinder looks "strange" or gets misclassified, sending defective parts into the `PASS` bin.

**Core Engineering Research Question ([`docs/problem_statement.md`](./problem_statement.md)):**  
> *Can independent state verification and fault-aware recovery improve the reliability of a vision-guided robotic inspection and manipulation workflow under controlled perception and execution disturbances?*

**Our Solution Principle:** Never trust command completion. Always check **physical evidence** (contacts, jaw width, height lifted, settled position, and vision boundaries), quarantine uncertain parts (`UNCERTAIN`), recover with **strict retry limits**, and **stop safely** when recovery fails.

---

## 2. Physical Robot Cell & Coordinate Geometry

### Plain-Language Intuition
Think of a 3-joint robotic crane bolted just left of a rectangular table, watched from straight above by a ceiling camera:
- Joint 1 (`base_yaw_joint`) spins left/right around the floor pole.
- Joint 2 (`shoulder_joint`) lifts the upper arm up/down.
- Joint 3 (`elbow_joint`) bends the forearm up/down so the parallel-jaw gripper points straight down at parts on the table.
- All 6 parts start on the front half of the table (`Y <= 0.080 m`), while 3 sorting bins (`pass_bin`, `defect_bin`, `uncertain_bin`) sit along the back (`Y = 0.305 m`).

### Exact Engineering Specifications ([`inspection_cell.xml`](../simulation/models/inspection_cell.xml), [`simulation.yaml`](../config/simulation.yaml))
- **World Physics (`<option>`):** Timestep `dt = 0.002 s` (`500.000 Hz`), gravity `[0.000, 0.000, -9.810] m/s^2`.
- **Table (`table_top`):** Centred at `(0.550, 0.000, 0.300) m`, half-extents `(0.400, 0.450, 0.050) m` $\to$ table surface lies at **`Z = 0.350 m`**, covering `X in [0.150, 0.950] m`, `Y in [-0.450, 0.450] m`.
- **3-DOF Arm + Gripper:**
  - `robot_base`: world position `(-0.100, 0.000, 0.180) m`.
  - `yaw_turret`: `+0.180 m` Z on base; `upper_arm` `+0.180 m` Z on turret $\to$ shoulder pivot at world **`(-0.100, 0.000, 0.540) m`**.
  - Link lengths: `upper_arm` $L_1 = 0.450\text{ m}$, `forearm` (`0.300 m`) + `gripper_base` (`0.100 m` to `tool_tip`) $L_2 = 0.400\text{ m}$ $\to$ maximum reach **`0.850 m`**.
  - Joints & Actuators:
    - `base_yaw_joint`: range `[-3.142, +3.142] rad` (`±180.000°`), `damping = 5.000`, `kp = 160.000`.
    - `shoulder_joint`: range `[-1.571, +1.571] rad` (`±90.000°`), `damping = 4.000`, `kp = 200.000`, `gravcomp="1"`.
    - `elbow_joint`: range `[-2.094, +2.094] rad` (`±120.000°`), `damping = 3.000`, `kp = 140.000`, `gravcomp="1"`.
  - Parallel-Jaw Gripper:
    - `left_finger_joint` (`+Y`) and `right_finger_joint` (`-Y`), `0.000..0.045 m` each, coupled via `gripper_tendon` + equality constraint (`polycoef="0 1 0 0 0"`) and driven by `gripper_motor` (`kp = 600.000`, `forcerange = [-40.000, +40.000] N`).
    - Total width: `min = 0.000 m`, `max = 0.090 m`, `open_width_m = 0.080 m`, `close_width_m = 0.000 m`.
    - Finger pad dimensions: `length = 0.040 m`, `thickness = 0.016 m`, `height = 0.024 m`, contact friction `1.200 0.010 0.001`, `condim="4"`.
- **Overhead Camera (`overhead_rgbd_camera`):** World `(0.550, 0.000, 1.450) m` (`1.100 m` above table), `quat = (1.000, 0.000, 0.000, 0.000)`, `fovy = 52.000°`, resolution **`1280 x 960 px`**, valid depth `[0.100, 3.000] m`, observation pose `observe_arm_angles_deg = [90.000°, -45.000°, 60.000°]`.
- **Workspace Bounds (`workspace.task_bounds`):** `X in [0.150, 0.950] m`, `Y in [-0.400, 0.400] m`, `Z in [0.360, 1.200] m`.
- **6 Dynamic Parts & 3 Sorting Bins:**

| Body Name (`ObjectSpec`) | Shape & Colour | Half-Height (m) | Nominal Centre Z (m) | Grasp Z Offset (m) | Width (m) | Default XML State |
|---|---|---|---|---|---|---|
| `part_block` | Red Box (`0.050 x 0.040 x 0.050`) | `0.025` | `0.375` | `0.012` | `0.040` | Diagonal off-centre crack |
| `part_block_2` | Red Box (`0.050 x 0.040 x 0.050`) | `0.025` | `0.375` | `0.012` | `0.040` | Clean (`alpha = 0.000`) |
| `part_cylinder` | Cyan Cylinder (`r=0.020, h=0.060`) | `0.030` | `0.380` | `0.008` | `0.040` | Clean (`alpha = 0.000`) |
| `part_cylinder_2` | Cyan Cylinder (`r=0.020, h=0.060`) | `0.030` | `0.380` | `0.008` | `0.040` | L-shaped crack (`l_shape`) |
| `part_small_block` | Yellow Box (`0.036 x 0.032 x 0.036`) | `0.018` | `0.368` | `0.010` | `0.032` | Clean (`alpha = 0.000`) |
| `part_small_block_2` | Yellow Box (`0.036 x 0.032 x 0.036`) | `0.018` | `0.368` | `0.010` | `0.032` | Cross crack (`cross`) |

- **3 Sorting Bins (3-Slot Capacity Each):**
  - Centres ([`src/verification/policy.py`](../src/verification/policy.py)): `pass_bin = (0.270, 0.305) m` (Green), `defect_bin = (0.450, 0.305) m` (Red), `uncertain_bin = (0.630, 0.305) m` (Yellow).
  - Wall height: `0.046 m` (`center Z = 0.373 m`, `half_z = 0.023 m`, top `Z = 0.396 m`).
  - Inner cavity per bin: `X` width `0.130 m` (`±0.065 m`), `Y` length `0.250 m` (`±0.125 m`).
  - 3 non-overlapping Y slots (`BIN_SLOT_OFFSETS`): `(0.000, +0.060) m`, `(0.000, 0.000) m`, `(0.000, -0.060) m`.

---

## 3. Complete End-to-End Walkthrough

### Plain-Language Story
Instead of moving to the camera before every single item, the robot acts like a focused human inspector:
1. **Park out of the way and snap 1 RGB-D photo** of the table.
2. **YOLO ("Where are the parts?")** finds all objects in that single frame and depth math computes their 3D `(X, Y, Z)` positions.
3. **Detection Validator ("Wait—are these real table parts?")** strips out anything inside sorting bins, low-confidence noise, weird heights, or overlapping duplicate boxes, naming each clean find `det_01_<class>`, `det_02_<class>`, etc.
4. **Loop through each part one by one:**
   - **CrackCNN ("Is this part broken?")** zooms into that part's crop from the saved photo and outputs `PASS`, `DEFECT`, or `UNCERTAIN`.
   - **Arm Pick + GraspVerifier ("Did I truly grab it?")** lowers to the YOLO coordinate, squeezes, lifts, and checks finger sensors + height lifted.
   - **Arm Place + PlacementVerifier ("Did it land cleanly in the bin?")** lowers into the chosen bin slot, opens fingers, settles, and verifies `(X, Y, Z)` error and zero velocity.
   - **If anything failed** (missed grasp, dropped part, wrong placement), **Recovery** safely opens fingers, goes back to the camera pose, takes a fresh scan, and retries (up to `max_pick_retries = 2`).
5. **Final Audit Record:** Every part leaves a complete receipt (`InspectionRecord`) in JSON/CSV.

### Exact Technical Pipeline (`scripts/yolo_vision_guided_pick_demo.py` $\to$ `src/application/inspection_cell.py`)

```mermaid
flowchart TD
    S["Move arm to observe pose (90, -45, 60 deg) & settle 25 steps"] --> CAP["RGBDCamera.capture_rgbd(include_segmentation=False)"]
    CAP --> YOLO["YOLOLocaliser.localise(): RGB->BGR YOLO11n-seg (mps, conf>=0.250) + mask depth median + half_height"]
    YOLO --> PFAULT["apply_perception_fault() [M11 benchmark hook, no-op in nominal]"]
    PFAULT --> VAL["DetectionValidator.validate(): conf>=0.250, bin exclusion, workspace, Z check, IoU<0.450, sep>=0.055m"]
    VAL --> LOOP{"Next ValidatedDetection?"}
    LOOP -- "None left & handled < targets & reobserve < 1" --> RESCAN["Re-observe once (catches transient missed detection)"] --> YOLO
    LOOP -- "Done" --> SUMMARY["Return InspectionRunSummary (JSON / CSV)"]
    LOOP -- "Part det_i" --> CROP["extract_component_crop(padding=1.500) -> 224x224"]
    CROP --> CNN["CrackInspector.inspect(): CrackCNN (mps) -> enforce_inspection_safety_policy (>=0.700)"]
    CNN --> SLOT["allocate_bin_slot(): PASS->(0.270,0.305), DEFECT->(0.450,0.305), UNCERTAIN->(0.630,0.305) ±0.060m"]
    SLOT --> EXEC["PickAndPlaceExecutor.execute() with estimated_object_xyz (DLS IK + CollisionChecker)"]
    EXEC --> GV{"GraspVerifier & PlacementVerifier PASS?"}
    GV -- "Yes" --> REC_OK["Save SUCCESS / RECOVERED_SUCCESS InspectionRecord"] --> LOOP
    GV -- "No & attempts < 2" --> RET["Safe retreat -> observe pose -> re-localise within 0.120m -> retry"] --> EXEC
    GV -- "No & retries exhausted" --> STOP["Safe park to initial_angles_deg -> save FAILED_SAFE_STOP"] --> LOOP
```

#### Step-by-Step Math & Thresholds
1. **Camera Intrinsics & Frame Transform (`src/perception/calibration.py`, `transforms.py`, `depth.py`, `back_projection.py`):**
   - Pinhole intrinsics for `1280 x 960` at `fovy = 52.000°`:
     $$f_y = f_x = \frac{960 / 2}{\tan(52.000^\circ / 2)} = 984.146\text{ px}, \quad c_x = \frac{1280 - 1}{2} = 639.500\text{ px}, \quad c_y = 479.500\text{ px}$$
   - OpenGL (`+X` right, `+Y` up, `-Z` forward) $\to$ OpenCV optical (`+X` right, `+Y` down, `+Z` forward):
     $$R_{\text{world,opt}} = R_{\text{mj}} \cdot \operatorname{diag}(1.000, -1.000, -1.000)$$
   - Metric depth clamped to `[0.100, 3.000] m`. Each valid pixel $(u, v)$ projects via $((u - c_x)Z/f_x, (v - c_y)Z/f_y, Z)$ into world frame using $T_{\text{world,camera}}$.
2. **YOLO 3D Localisation (`src/perception/yolo_localisation.py`):**
   - `YOLOSegmenter` runs `yolo11n-seg.pt` (`runs/segment/runs/segment/inspection_v1/weights/best.pt`, `device="mps"`, `conf = 0.250`, `retina_masks=True`, mask threshold `> 0.500`).
   - Note: Simulator segmentation is strictly disabled (`include_segmentation=False`, verified `frame.segmentation is None`).
   - Requires `valid_depth_count >= 25` pixels (`min_object_pixels = 25`). Takes `surface = np.median(points_world, axis=0)` and reconstructs upright centre `Z = 0.350 + half_height` (`0.025`, `0.030`, or `0.018 m`).
3. **Detection Validator (`src/inspection/validation.py`):**
   - **Confidence gate:** rejects `< 0.250`.
   - **Sorting-bin exclusion (`DEFAULT_BIN_ZONES`):** rejects any detection whose XY lies within `±0.095 m` in X and `±0.160 m` in Y around `(0.270, 0.305)`, `(0.450, 0.305)`, or `(0.630, 0.305)` (prevents re-picking sorted parts or bin walls).
   - **Workspace gate:** rejects if grasp target `[x, y, z + grasp_z_offset_m]` falls outside `workspace.task_bounds`.
   - **Height consistency:** rejects if `|z - (0.350 + half_height)| > 0.045 m`.
   - **Duplicate suppression:** rejects lower-confidence overlapping masks (`mask IoU >= 0.450`) or centres closer than `0.055 m`.
   - **Vision-only IDs:** Sorts survivors spatially `(X, Y)` and assigns `det_01_<class> .. det_0N_<class>`. *(Simulator body matching via `_resolve_sim_body_for_verification` runs strictly post-validation inside the MuJoCo execution wrapper so `GraspVerifier` knows which physics freejoint to inspect; perception never reads simulator poses).*
4. **Defect Inspection & Safety Policy (`src/perception/crack_inspector.py`, `src/verification/policy.py`):**
   - `extract_component_crop()` takes a `1.500x` padded square around `mask > 0.500`, resized (`cv2.INTER_AREA`) to `224 x 224` and normalized `(x / 255.000 - 0.500) / 0.500`.
   - `CrackCNN` (4 `Conv2d`+`BatchNorm2d`+`ReLU` blocks `3->16->32->64->128`, 3 `MaxPool2d(2)`, `AdaptiveAvgPool2d(1)`, `Dropout(0.300)`, `Linear(128, 2)`).
   - Strict policy (`enforce_inspection_safety_policy`):
     - `p_crack >= 0.700` $\to$ **`DEFECT`** $\to$ `defect_bin` `(0.450, 0.305)`
     - `raw_decision == "PASS"` and `p_normal >= 0.700` and `p_crack < 0.700` $\to$ **`PASS`** $\to$ `pass_bin` `(0.270, 0.305)`
     - Otherwise $\to$ **`UNCERTAIN`** $\to$ `uncertain_bin` `(0.630, 0.305)`
5. **FK, DLS IK & Collision Checking (`src/manipulation/kinematics.py`, `collision_checker.py`, `controller.py`):**
   - DLS solver iteratively solves $(J^\top J + \lambda^2 I)\Delta q = J^\top e$ with damping $\lambda = 0.050$, position tolerance `0.002 m`, max `200` iterations, max step `0.150 rad`, plus 4 yaw-aligned fallback seeds `atan2(dy, dx)` to escape elbow singularities.
   - `RobotController.move_to_rad()` uses cosine easing $\alpha = 0.500(1.000 - \cos(\pi u))$ over `move_duration_s = 0.700 s` (`position_tolerance = 0.005 rad`, `velocity_tolerance = 0.005 rad/s`), querying `CollisionChecker.check_state()` every `0.002 s` physics step (`abort_on_collision=True`).
   - `CollisionChecker` checks MuJoCo contact buffers (`dist <= 0.000 m`) across `6` robot geoms vs `17` environment geoms (`table_top`, `4` legs, `12` bin walls) plus analytical 3D `_capsule_box_signed_distance()` so fast capsules cannot tunnel through thin boxes.
6. **Independent Verification (`src/manipulation/verification.py`):**
   - `GraspVerifier` requires **all four physical conditions** without reading gripper commands:
     1. Both `left_finger_pad` and `right_finger_pad` contact the target object (`dist <= 0.001 m`).
     2. `norm(object_pos - ee_pos) <= 0.045 m`.
     3. `opening_width >= 0.010 m` (proves jaws did not shut on empty air).
     4. If lifted (`expect_lifted=True`): `height_gain >= 0.060 m` and `support_contact == False`.
   - `PlacementVerifier` requires: `carried == False`, `speed <= 0.030 m/s`, `support_contact == True`, `|z - (0.350 + half_height)| <= 0.015 m`, and `xy_error <= 0.035 m`.

---

## 4. Complete Codebase Reference

| Package / File | Role in Plain English | Key Classes / Functions & Inputs $\to$ Outputs |
|---|---|---|
| [`src/manipulation/config.py`](../src/manipulation/config.py) | Loads all YAML settings and MuJoCo XML | `load_simulation_config()`, `load_model()` $\to$ `(MjModel, MjData)` |
| [`src/manipulation/kinematics.py`](../src/manipulation/kinematics.py) | Maps joint angles $\leftrightarrow$ 3D hand position | `ForwardKinematics`, `InverseKinematicsSolver.solve(xyz)` $\to$ `IKResult` |
| [`src/manipulation/controller.py`](../src/manipulation/controller.py) | Smoothly drives the 3 arm motors | `RobotController.move_to_rad(..., abort_on_collision=True)` $\to$ `MoveResult` |
| [`src/manipulation/gripper.py`](../src/manipulation/gripper.py) | Opens and closes parallel fingers | `GripperController.open()`, `.close()` $\to$ `GripperStatus` |
| [`src/manipulation/collision_checker.py`](../src/manipulation/collision_checker.py) | Stops before hitting table, bins, or self | `CollisionChecker.check_state()`, `_capsule_box_signed_distance()` $\to$ `CollisionReport` |
| [`src/manipulation/objects.py`](../src/manipulation/objects.py) | Reads object poses & finger normal forces | `ObjectManager.get_pose()`, `.get_contacts()` |
| [`src/manipulation/workspace.py`](../src/manipulation/workspace.py) | Maps where the arm can safely reach | `WorkspaceAnalyzer.sample_grid()` $\to$ CSV / 3D plot |
| [`src/manipulation/fault_injection.py`](../src/manipulation/fault_injection.py) | Deliberately injects 5 physical grasp/place faults | `FaultType`, `FaultConfig`, `FaultInjector` |
| [`src/manipulation/verification.py`](../src/manipulation/verification.py) | Independent grasp & placement judge | `GraspVerifier.verify()`, `PlacementVerifier.verify()` |
| [`src/manipulation/pick_and_place.py`](../src/manipulation/pick_and_place.py) | Runs 10-step pick-to-place motion + checks | `PickAndPlaceExecutor.execute()` $\to$ `PickPlaceResult` |
| [`src/perception/camera_config.py`](../src/perception/camera_config.py) | Loads camera resolution & depth limits | `load_perception_config()` $\to$ `CameraConfig` |
| [`src/perception/calibration.py`](../src/perception/calibration.py) | Computes focal length & optical centre | `CameraIntrinsics.from_mujoco()` |
| [`src/perception/transforms.py`](../src/perception/transforms.py) | Converts MuJoCo camera axes to OpenCV axes | `CameraExtrinsics.from_mujoco()`, `.camera_to_world()` |
| [`src/perception/depth.py`](../src/perception/depth.py) | Converts OpenGL depth buffer to real metres | `ndc_to_metric_depth()`, `sanitize_metric_depth()` |
| [`src/perception/back_projection.py`](../src/perception/back_projection.py) | Turns `(u, v, depth)` pixels into 3D points | `backproject_pixel()`, `backproject_to_world()` |
| [`src/perception/camera.py`](../src/perception/camera.py) | Renders overhead RGB + metric depth frames | `RGBDCamera.capture_rgbd()` $\to$ `RGBDFrame` |
| [`src/perception/point_cloud.py`](../src/perception/point_cloud.py) | Builds 3D coloured point clouds | `generate_point_cloud()` $\to$ `PointCloud` |
| [`src/perception/localisation.py`](../src/perception/localisation.py) | Milestone 6 non-AI geometric baseline | `GeometricLocaliser.localise_geom()` $\to$ `LocalisationResult` |
| [`src/perception/yolo_localisation.py`](../src/perception/yolo_localisation.py) | Finds parts with YOLO & estimates 3D centres | `YOLOSegmenter.detect()`, `YOLOLocaliser.localise()` |
| [`src/perception/crack_inspector.py`](../src/perception/crack_inspector.py) | Crops ROI & classifies surface defects | `extract_component_crop()`, `CrackCNN`, `CrackInspector.inspect()` |
| [`src/perception/defect_randomiser.py`](../src/perception/defect_randomiser.py) | Randomises 5 crack shapes & freejoint poses | `apply_random_defect()`, `set_body_free_pose()` |
| [`src/inspection/validation.py`](../src/inspection/validation.py) | Filters bad YOLO predictions & assigns vision IDs | `DetectionValidator.validate()` $\to$ `DetectionValidationReport` |
| [`src/inspection/record.py`](../src/inspection/record.py) | Structured per-part logs & JSON/CSV export | `InspectionRecord`, `RecoveryAttempt`, `InspectionRunSummary` |
| [`src/verification/policy.py`](../src/verification/policy.py) | Quarantine safety rule & bin slot allocator | `enforce_inspection_safety_policy()`, `allocate_bin_slot()` |
| [`src/recovery/faults.py`](../src/recovery/faults.py) | Injects 4 perception faults cleanly | `PerceptionFaultType`, `CombinedFaultScenario`, `apply_perception_fault()` |
| [`src/recovery/policy.py`](../src/recovery/policy.py) | Retry & re-observation budget bounds | `RecoveryPolicy` (`max_pick_retries=2`, `max_reobserve_attempts=1`) |
| [`src/application/inspection_cell.py`](../src/application/inspection_cell.py) | Runs complete `baseline` vs `proposed` trials | `ReliableInspectionRunner.run_trial()`, `randomise_world_scene()` |
| [`src/task_planning/__init__.py`](../src/task_planning/__init__.py) | Empty placeholder reserved for future Agentic LLM milestone | *(No active code yet)* |

### Key Configuration, Scripts, Experiments & Tests
- **Configuration & Model:** [`config/simulation.yaml`](../config/simulation.yaml), [`simulation/models/inspection_cell.xml`](../simulation/models/inspection_cell.xml).
- **Main Sorting Application:** [`scripts/yolo_vision_guided_pick_demo.py`](../scripts/yolo_vision_guided_pick_demo.py) (plus milestone demos: `check_model.py`, `vision_guided_pick_demo.py`, `yolo_crack_inspection_demo.py`, `yolo_object_stacking_demo.py`, `fault_injection_demo.py`, etc.).
- **Dataset / Training / Benchmark Scripts:** [`experiments/generate_yolo_dataset.py`](../experiments/generate_yolo_dataset.py), [`experiments/train_yolo.py`](../experiments/train_yolo.py), [`experiments/generate_crack_dataset.py`](../experiments/generate_crack_dataset.py), [`experiments/train_crack_classifier.py`](../experiments/train_crack_classifier.py), [`experiments/run_reliability_experiments.py`](../experiments/run_reliability_experiments.py).
- **Automated Tests (`65` total):**
  - `tests/unit/` (`43` tests): kinematics, controller limits, gripper, collision checker, workspace, model/config, objects/verifiers, perception math, M10 `test_inspection_and_verification.py`, M12.1 `test_m12_experiment_validation.py`, and M12.2 `test_m12_2_reliability_improvements.py` (covers finger-width/clearance margins, adaptive bin-front recovery, `uncertain_bin` overhang placement, and vertical safe retreat).
  - `tests/integration/` (`16` tests): controller collision/accuracy, physical grasping/slip/drop, RGB-D rendering & localisation, and M11 `test_m11_fault_recovery.py`.
  - `tests/system/` (`6` tests): IK system, pick-and-place E2E, and geometric vision-guided pick.

---

## 5. Reliability Testing & Fault-Injection Deep Dive

### Plain-Language Intuition
Imagine crash-testing a car: you don't wait for a highway accident—you test specific failures on a track and compare a car **without** airbags/ABS (`Baseline`) against one **with** sensors, safety checks, and recovery (`Proposed`):
- **Baseline mode (`mode="baseline"`):** Takes raw YOLO detections (`_raw_detections_without_validation`), never retries (`max_pick_retries = 0`, `max_reobserve_attempts = 0`), and lets bad bin targets or dropped picks fail outright.
- **Proposed mode (`mode="proposed"`):** Filters bad targets with `DetectionValidator`, checks every grasp/placement via `GraspVerifier` & `PlacementVerifier`, retries failed picks by retreating to the camera pose and re-localising (`max_pick_retries = 2`), runs `1` bounded re-observation scan for missed objects (`max_reobserve_attempts = 1`), quarantines ambiguous parts (`UNCERTAIN`), and executes a safe park (`FAILED_SAFE_STOP`) if retries run out.

### A. All 4 Perception Faults (`src/recovery/faults.py`)

| Fault Name | Plain-Language Meaning | Exact Code Injection | How `Proposed` Detects & Handles It |
|---|---|---|---|
| `MISSED_DETECTION` | Camera/YOLO momentarily overlooks 1 part on glance 1 | Pops 1 valid detection from `disturbed` when `attempt == 0` | After sorting seen parts (`handled < targets`), `max_reobserve_attempts = 1` re-scans table, ignores sorted parts inside `bin_zones`, picks the missed part (`RECOVERED_SUCCESS`). |
| `LOCALISATION_OFFSET` | Depth or mask noise shifts 3D estimate by `7 cm` (`(0.000, -0.070) m`) | Shifts `estimated_center_world_m` on `attempt == 0` | Robot closes on empty air $\to$ `GraspVerifier` catches `GRIPPER_CLOSED_EMPTY` (`opening_width = 0.000 m`) $\to$ safe retreat + re-observe clears error $\to$ `RECOVERED_SUCCESS`. |
| `FALSE_POSITIVE_BIN` | YOLO mistakes a bin label/wall for a table part at `(0.450, 0.300) m` | Inserts fake high-conf (`0.940`) detection inside `defect_bin` | `DetectionValidator` checks `DEFAULT_BIN_ZONES` (`±0.095 x ±0.160 m`) and rejects it *before* the arm moves (`rejected_detections >= 1`). |
| `UNCERTAIN_CROP_BLUR` | Glare washes out part surface contrast (`76.000%` faded toward mean colour) | Blends ROI crop `0.240 * patch + 0.760 * mean` on `attempt == 0` | `CrackInspector` yields intermediate confidence (`0.468` crack on tested `part_block`) $\to$ `enforce_inspection_safety_policy()` routes safely to `uncertain_bin`, never `PASS`. |

### B. All 5 Manipulation Faults (`src/manipulation/fault_injection.py`, `pick_and_place.py`)

| Fault Name | Plain-Language Meaning | Exact Code Injection | Independent Physical Evidence Caught |
|---|---|---|---|
| `MISSED_GRASP` | Arm aims slightly off target over empty table | Adds `grasp_xy_offset_m = (0.000, -0.080) m` to `grasp_xyz` | `GraspVerifier`: zero finger contacts & `width = 0.000 m < 0.010 m` $\to$ `GRIPPER_CLOSED_EMPTY`. `Proposed` re-observes & retries (or safe-stops if persistent). |
| `INSUFFICIENT_CLOSURE` | Gripper motor stops early and never pinches the object | Closes to `0.065 m` (`> 0.040 m` part width) instead of `0.000 m` | `GraspVerifier`: zero finger contacts, `dist_to_tip > 0.045 m`, `height_gain = 0.000 m`. |
| `LOW_FRICTION_SLIP` | Greasy finger pads lose grip during lifting | Sets `geom_friction[:, 0] = 0.020` on pads + part (`finally: restore()`) | `GraspVerifier`: part slides out during lift $\to$ `GRIPPER_CLOSED_EMPTY`. `Proposed` clears transient fault, re-observes upright block, re-picks (`RECOVERED_SUCCESS`). |
| `TRANSPORT_DROP` | Part falls out mid-air while carrying to the bin | Moves halfway, opens gripper, steps `200` steps (`0.400 s`) | Second `GraspVerifier` check (`previously_grasped=True`) returns `OBJECT_DROPPED` at `TRANSPORT_VERIFICATION`. |
| `WRONG_DESTINATION` | Arm drops object `~15.6 cm` away from target bin | Adds `wrong_destination_offset_xy_m = (0.120, -0.100) m` | `PlacementVerifier` measures `xy_error > 0.035 m` $\to$ `PLACEMENT_FAILED`. |

---

## 6. Measured Simulation Results

*(All numbers directly observed from latest runs after final configuration/code edits; **MuJoCo simulation only**.)*

### A. Perception Models (`YOLO11n-seg` & `CrackCNN`)
- **YOLO11n-seg (`30`-image / `90`-instance test set, [`computer_vision_yolo_implementation.md`](./learning/computer_vision_yolo_implementation.md)):**
  - `Box Precision = 0.996`, `Box Recall = 1.000`, `Box mAP@50 = 1.000`, `Box mAP@50–95 = 0.921` (`0.9213`).
  - `Mask Precision = 0.996`, `Mask Recall = 1.000`, `Mask mAP@50 = 1.000`, `Mask mAP@50–95 = 0.725` (`0.7249`).
- **Retrained Multi-Shape / Random-Location `CrackCNN` (`datasets/inspection/crack_v1/`, `1,800` images: `1,200` train / `300` val / `300` test across `line`, `l_shape`, `cross`, `branch`, `chip`):**
  - Best validation accuracy: **`100.000%` (`1.0000`)**.
  - Held-out test loss: **`0.017`** (`0.0174`) | Test accuracy: **`100.000%`** (`150` normal / `0` false crack / `0` missed cracks / `150` detected cracks; Precision `1.000`, Recall `1.000`, F1 `1.000`).

### B. M12.1 / M12.2 Validated 10-Seed Reliability Benchmarks (`experiments/run_reliability_experiments.py`)
Expanding from `3` to **`10` independent random seeds** (`[7, 17, 27, 37, 47, 57, 67, 77, 87, 97]`, **`140` complete MuJoCo trials** across `7` scenarios and `2` modes) with `randomise=True` enabled on **every** scenario initially uncovered two concrete defects in `M12.1`: (`1`) `seed = 57` `forearm_link` bin-overhang collision when placing `part_small_block` into `uncertain_bin` (`(0.630, 0.365) m`, capping `nominal_randomised`, `false_positive_bin`, and `missed_detection` at `98.333%`), and (`2`) `low_friction_slip` recovery hitting `defect_bin_front` with `0.080 m` wide jaws on `seed = 37` (`50.000%` recovery).

In **M12.2**, without modifying `Baseline` behaviour or relaxing any benchmark metric:
- `CollisionChecker` gained `finger_width_m` and `min_clearance_m` (`mj_geomDistance`) planning checks (`>= 4.5 mm`–`6.0 mm` safety margins against PD servo droop & joint-space interpolation arcs).
- `Proposed` gained `adaptive_approach_width` (narrowing wide `0.080 m` jaws down to `>= width + 0.012 m` only when finger pads approach obstacles), `adaptive_placement` (joint-space descent verification + inner-slot fallback `get_alternate_bin_slots` inside the same bin + occupied-slot tracking + vertical retreat on abort), table-safe drop before re-observation when holding after placement failure, and immediate safe-stop on unchanged unreachable `APPROACH` targets.

Exact M12.2 metrics (`Validation: PASSED`, `quarantine_safety_violations = 0`) from [`benchmarks/reliability_summary.csv`](../benchmarks/reliability_summary.csv) and [`benchmarks/reliability_results.json`](../benchmarks/reliability_results.json):

| Scenario | Mode | Trials / Expected Parts | Processed | Succeeded | Recovered | Failed Records | Rejected Noise | Faults Inj | Task Success Rate | Grasp Success Rate | Placement Success Rate | Recovery Rate | Mean Trial Time ± Std (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `nominal_randomised` | `baseline` | `10 / 60` | `60` | `59` | `0` | `1` | `0` | `0` | `98.333%` | `100.000%` | `98.333%` | `N/A` | `12.635 ± 0.598` |
| `nominal_randomised` | `proposed` | `10 / 60` | `60` | **`60`** | `0` | **`0`** | `0` | `0` | **`100.000%`** | **`100.000%`** | **`100.000%`** | `N/A` | `13.035 ± 0.361` |
| `false_positive_bin` | `baseline` | `10 / 60` | `70` | `48` | `0` | `22` | `0` | `10` | `80.000%` | `75.714%` | `68.571%` | `N/A` | `11.995 ± 0.838` |
| `false_positive_bin` | `proposed` | `10 / 60` | `60` | **`60`** | `0` | **`0`** | `10` | `10` | **`100.000%`** | **`100.000%`** | **`100.000%`** | `N/A` | `11.825 ± 0.271` |
| `missed_detection` | `baseline` | `10 / 60` | `50` | `49` | `0` | `1` | `0` | `10` | `81.667%` | `100.000%` | `98.000%` | `N/A` | `9.855 ± 0.224` |
| `missed_detection` | `proposed` | `10 / 60` | `60` | **`60`** | `10` | **`0`** | `50` | `10` | **`100.000%`** | **`100.000%`** | **`100.000%`** | **`100.000%`** (`10/10`) | `12.306 ± 0.323` |
| `localisation_offset` | `baseline` | `10 / 10` | `10` | `0` | `0` | `10` | `0` | `10` | `0.000%` | `0.000%` | `0.000%` | `N/A` | `2.038 ± 0.286` |
| `localisation_offset` | `proposed` | `10 / 10` | `10` | **`10`** | `10` | `0` | `80` | `10` | **`100.000%`** | **`100.000%`** | **`100.000%`** | **`100.000%`** (`10/10`) | `4.847 ± 0.554` |
| `low_friction_slip` | `baseline` | `10 / 10` | `10` | `0` | `0` | `10` | `0` | `10` | `0.000%` | `50.000%` | `0.000%` | `N/A` | `1.801 ± 0.231` |
| `low_friction_slip` | `proposed` | `10 / 10` | `10` | **`6`** | `6` | `4` | `94` | `10` | **`60.000%`** | **`70.000%`** | **`60.000%`** | **`60.000%`** (`6/10`) | `4.521 ± 0.871` |
| `persistent_missed_grasp` | `baseline` | `10 / 10` | `10` | `0` | `0` | `10` | `0` | `10` | `0.000%` | `0.000%` | `0.000%` | `N/A` | `1.818 ± 0.271` |
| `persistent_missed_grasp` | `proposed` | `10 / 10` | `10` | `0` | `0` | `10` *(Safe Stop)* | `120` | `30` | `0.000%` | `0.000%` | `0.000%` | `0.000%` *(Bounded, `0/10`)* | `6.613 ± 1.054` |
| `uncertain_glare` | `baseline` | `10 / 10` | `10` | `10` | `0` | `0` | `0` | `10` | `100.000%` (`1` `UNCERTAIN`, `0` false `PASS`) | `100.000%` | `100.000%` | `N/A` | `2.720 ± 0.250` |
| `uncertain_glare` | `proposed` | `10 / 10` | `10` | `10` | `0` | `0` | `40` | `10` | `100.000%` (`1` `UNCERTAIN`, `0` false `PASS`) | `100.000%` | `100.000%` | `N/A` | `2.656 ± 0.251` |

#### M12.2 Improvements, Remaining Physical Failures & Trade-offs
1. **`uncertain_bin` overhang & nominal placement solved (`98.333% -> 100.000%`):** `Proposed` eliminated the `seed = 57` failure across `nominal_randomised`, `false_positive_bin`, and `missed_detection` (`180/180` parts placed cleanly across all three 6-part scenarios, lifting `missed_detection` recovery from `90.909%` to `100.000%`), while preserving the `98.333%` / `80.000%` / `81.667%` `Baseline` control failure.
2. **`low_friction_slip` improved (`50.000% -> 60.000%`) with 4 honest physical limits remaining:**
   - **Fixed (`seed = 37`):** After dropping in front of `defect_bin_front` `(0.467, 0.107) m`, `adaptive_approach_width` narrowed jaws cleanly below `0.062 m` (`>= 4.5 mm` wall clearance), turning `seed = 37` into `RECOVERED_SUCCESS`.
   - **Remaining failures (`seeds 27, 47, 57, 97`):** Four physical 3-DOF cell limits remain genuinely unrecoverable and terminate via `FAILED_SAFE_STOP`: `seed = 27` dropped `1.6 cm` against `uncertain_bin_front` where a closed finger pad + half-block thickness overlaps the `0.046 m` bin wall without a 4th wrist-yaw DOF; `seed = 47` ejected outside `task_bounds`; `seed = 97` ejected to `(0.770, -0.229) m` beyond the `0.850 m` arm reach; `seed = 57` dropped mid-air directly inside `defect_bin`, outside the safe open-table pick region.
3. **Trade-offs:** Checking `mj_geomDistance` along joint-space waypoints and performing bounded safe-retreats adds minimal planning overhead (`nominal_randomised` mean time `13.035 s` vs `12.635 s` baseline; `persistent_missed_grasp` safe-stop `6.613 s`), while `seed = 97` stops after 1 unchanged unreachable retry instead of repeating identical failing IK moves.

*(Chart saved at [`benchmarks/reliability_comparison.png`](../benchmarks/reliability_comparison.png).)*

---

## 7. Real-World Bugs Discovered & How We Fixed Them

*(Consolidated across [`engineering_issues_and_fixes_log.md`](./learning/engineering_issues_and_fixes_log.md) Issues #1–#12 and M10–M12 verification audits)*

1. **Inverted Camera Axes (`transforms.py`):** MuJoCo cameras face `-Z` with `+Y` up, opposite OpenCV `+Z` forward / `+Y` down. Fixed with `R_world_opt = R_mj @ diag(1, -1, -1)`.
2. **Arm Self-Occlusion in Camera Frame:** `[0.000°, -30.000°, 30.000°]` hovered over the yellow block; moved observation pose to `[90.000°, -45.000°, 60.000°]`.
3. **Top-Face Z Bias (`GeometricLocaliser` / `YOLOLocaliser`):** Raw mask median biased upward toward the top face (`~0.400 m` instead of `0.375 m`) and included side-wall glare. Fixed via `6 mm` (`0.006 m`) top-band filtering / known `table_surface_z_m + half_height_m`.
4. **Full-Scene `CrackCNN` Memorisation & Resolution Drift:** Downscaling `640 x 480` $\to$ `192 x 144` blurred a `2 px` crack (`61.000%` acc); upgrading to `1280 x 960` without retraining broke edge scales (`97.160% PASS` on cracked block!); checkpoint freezing at Epoch 5 (`val_loss = 0.181`) failed on looser YOLO crops (`64.600%`). Fixed with `1.500x` ROI cropping (`224 x 224`), `val_loss` tie-breaking, crop jitter augmentation (`0.720x–1.120x` zoom, `±6.000%` shift, `±25.000°` rotation, `BORDER_REPLICATE`), and 5-shape varied-location training (`100.000%` test acc, `0.017` loss).
5. **Out-of-Distribution Colour Shortcut:** Training only on red `part_block` caused clean cyan `part_cylinder` to score `99.990% DEFECT` due to unseen cyan colour + rim shadow. Fixed by generating balanced `1,800`-image 3-part dataset across all shapes.
6. **Narrowphase Thin-Box Tunneling:** Capsules could pierce `table_top` (`0.050 m` half-thickness) without emitting `data.contact`. Added analytical `_capsule_box_signed_distance()` cross-check in `CollisionChecker`.
7. **Invisible Bin-Wall Collisions (`config/simulation.yaml`):** Physical sorting bins were absent from `collision.table_geoms`, masking `forearm_link`/`gripper_palm` bin impacts. Added all `12` bin wall geoms to `table_geoms`.
8. **Open-Gripper Bin Clearance (`0.053 m` Finger Span):** At `0.062 m` Y slot offset inside `±0.110 m` inner bin walls, `0.090 m`-open fingers (`0.045 + 0.008 = 0.053 m` radius) grazed `bin_back` during `RETREAT`. Moving bins to `Y = 0.305 m` (`±0.125 m` inner Y cavity, `±0.060 m` slots, `TABLE_Y_RANGE = (-0.260, 0.080)`) leaves `>= 0.012 m` finger clearance inside bins and `0.027 m` clearance from `Y = 0.080 m` parts.
9. **Re-Observation Loop Re-Picking Safe-Stopped Parts (`src/application/inspection_cell.py`):** In `persistent_missed_grasp`, `max_reobserve_attempts` initially re-queued `part_block` after it hit `FAILED_SAFE_STOP`. Fixed by tracking `handled_sim_bodies` (`completed | exhausted`) so safe-stopped parts are never picked again.

---

## 8. Exact Commands to Run Every Demo, Test & Benchmark

```bash
# 1. Run ALL 65 unit, integration, and system tests (use .venv_cv for PyTorch/Ultralytics)
./.venv_cv/bin/python -m unittest discover -s tests -v

# 2. Verify MuJoCo XML joint and dynamic object topology
./.venv_cv/bin/python scripts/check_model.py

# 3. Interactive 3D viewer on macOS (6 parts, 3-slot bins, real-time physics)
./.venv_cv/bin/mjpython scripts/yolo_vision_guided_pick_demo.py

# 4. Randomised 6-part sorting (random poses + random 5-shape cracks) + JSON inspection records
./.venv_cv/bin/python scripts/yolo_vision_guided_pick_demo.py --headless --randomise --seed 7 --report benchmarks/latest_run.json

# 5. Re-run M12.1 10-seed Baseline vs Proposed reliability benchmarks, validation assertions & plot
./.venv_cv/bin/python experiments/run_reliability_experiments.py

# 6. Regenerate varied crack dataset & retrain CrackCNN (optional)
./.venv_cv/bin/python experiments/generate_crack_dataset.py
./.venv_cv/bin/python experiments/train_crack_classifier.py
```

---

## 9. Senior Robotics Engineer Q&A & Interview Defense

1. **Q: Why didn't you just use MuJoCo object poses or simulator segmentation instead of YOLO + CNN?**  
   **A:** A physical robot does not have a simulator state oracle. Passing `include_segmentation=False` enforces a strict sensor boundary: perception sees only raw `1280 x 960` RGB + metric depth. Simulator poses (`ObjectManager.get_pose()`) are touched *only* for post-hoc telemetry (`localisation_error_m`) and mapping which simulated freejoint `GraspVerifier` should check in MuJoCo.

2. **Q: How do you separate `part_block` from `part_block_2` without cheating?**  
   **A:** `DetectionValidator` knows nothing about MuJoCo body names—it assigns vision IDs purely by spatial order (`det_01_block`, `det_02_block`). Only when handing the grasp over to MuJoCo's physical verifier does the simulator bridge look up the nearest remaining body of that class (`_resolve_sim_body_for_verification`), while the arm still targets strictly `estimated_center_world_m` from YOLO.

3. **Q: When a grasp fails, why move all the way back to the overhead camera to re-observe instead of just retrying the exact same `(X, Y, Z)` blindly?**  
   **A:** If the first grasp missed because of `LOCALISATION_OFFSET`, or if a low-friction slip nudged the part `3 cm` sideways across the table, re-grasping the *stale* `(X, Y, Z)` fails identically. Moving safely back to `observe_arm_angles_deg`, snapping a fresh RGB-D image, and running `DetectionValidator` refreshes `(X, Y, Z)` from live visual evidence (turning `0.000%` into `100.000%` across `10` randomised seeds on `localisation_offset`, and recovering `60.000%` vs `0.000%` baseline even when low-friction slips scatter parts across random table clutter and near bin walls).

4. **Q: How do you prevent infinite retry loops or unsafe behaviour when hardware breaks permanently?**  
   **A:** `RecoveryPolicy` enforces hard integer bounds (`max_pick_retries = 2`, `max_reobserve_attempts = 1`), `handled_sim_bodies` records parts that exhausted retries, and unchanged unreachable `APPROACH` targets (`seed = 97`) trigger immediate `unreachable_or_collision_safe_stop`. In `persistent_missed_grasp`, the robot attempts `1` initial pick + `2` bounded re-observe/retries (`6.613 s` mean across `10` seeds), parks safely at `initial_angles_deg` with open jaws, logs `FAILED_SAFE_STOP`, and exits cleanly—zero infinite loops.

5. **Q: Why didn't you just lower the CNN threshold from `0.700` to `0.500` to stop `UNCERTAIN` classifications?**  
   **A:** Lowering the confidence floor compromises factory safety by letting borderline guesses leak into `pass_bin`. Instead, we fixed the *data* (crop augmentation + 5 crack shapes across all 3 parts) while preserving the `0.700` quarantine band (`enforce_inspection_safety_policy` strictly routes anything below `0.700` normal or ambiguous to `uncertain_bin`). In `uncertain_glare`, `0` blurred defective parts were ever routed to `PASS`.

6. **Q: What happens if a tall cylinder tips onto its side after slipping?**  
   **A:** Our tests caught this exact real physics failure! `YOLOLocaliser` estimates Z centres via `table_surface_z_m + upright_half_height` (`0.350 + 0.030 = 0.380 m`). Once `part_cylinder` falls on its side (`center Z = 0.370 m`) or rolls away (`> 0.120 m`), the upright assumption breaks—so after bounded retries, our verifier refuses to claim false success and triggers `FAILED_SAFE_STOP`. Solving fallen cylinders in future work requires full 6-DOF pose estimation / point-cloud PCA orientation.

7. **Q: Why run `YOLOSegmenter` once up front while running `CrackCNN` per part inside the loop?**  
   **A:** `observe_and_localise` runs camera rendering + `YOLO11n-seg` **once** on the full scene (`image_rgb` + all `6` masks saved) to avoid `5` redundant arm camera swings. Running the compact 4-layer `CrackCNN` on each `224 x 224` crop takes only a few milliseconds on `mps` right before each pick while reusing that same initial `image_rgb`.

8. **Q: What breaks first when moving this from MuJoCo to a real physical robot?**  
   **A:** Domain gap (real camera sensor noise, lens distortion, specular reflections, variable ambient lighting), stereo/ToF depth holes on shiny or dark surfaces, actuator backlash/compliance (not perfect MuJoCo PD servos), calibration drift between camera extrinsics and robot base, and unmodelled 3D background clutter.

---

## 10. Honest Scope, Simulation Assumptions & Limitations

- **Simulation-only metrics:** Every metric in Section 6 comes from MuJoCo physics (`dt = 0.002 s`) with clean pinhole optics and fixed overhead lighting, **not** physical hardware trials.
- **Sample size:** The M12.1 / M12.2 validated benchmark covers `10` random seeds (`[7, 17, 27, 37, 47, 57, 67, 77, 87, 97]`, `140` total trials across `7` fully randomised scenarios and `2` modes). Larger seed sweeps (`30–50+` seeds) would narrow confidence intervals even further.
- **Fixed visual classes & textures:** `YOLO11n-seg` and `CrackCNN` rely on synthetic MuJoCo appearances (`red box`, `cyan cylinder`, `yellow small_block`, dark surface geoms). Changing object colours, lighting, or camera mount height requires dataset regeneration or domain randomisation.
- **3-DOF upright assumption:** The 3-DOF arm has vertical down-pointing jaws only (`no wrist pitch/roll`), so parts must rest upright inside `Y in [-0.260, 0.080] m` and cannot be picked from arbitrary side orientations.
- **No ROS 2 / Agentic LLM live yet:** `src/task_planning/` and `interfaces/`/`launch/` are preserved as modular architectural placeholders for future milestones (M13+ Agentic Inspection Layer).
