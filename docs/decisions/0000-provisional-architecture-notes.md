# System Architecture

## 1. Purpose

This document describes the proposed software architecture for the Reliable Vision-Guided Robotic Inspection and Manipulation system.

The architecture separates perception, inspection, planning, manipulation, verification and recovery so that each capability can be developed and tested independently.

The architecture is provisional. ROS 2 package boundaries and deployment details will be finalised after a native macOS compatibility spike and a minimal simulation prototype.

## 2. Architectural Principles

1. **Separation of responsibilities:** each component has one primary responsibility.
2. **Explicit interfaces:** components exchange documented data rather than accessing each other's internal state.
3. **Deterministic execution boundary:** learned models may propose decisions, but deterministic software validates actions before execution.
4. **Independent verification:** task success is assessed from observed state, not inferred from command completion alone.
5. **Testability:** core logic should be unit-testable without the full simulator.
6. **Incremental complexity:** start with one camera, one object type and a fixed robot cell; expand only after the baseline works.
7. **Reproducibility:** scenarios, seeds, configuration and results are recorded.

## 3. High-Level Architecture

```text
                 +---------------------------+
                 |      Application          |
                 |   Inspection Workflow     |
                 +-------------+-------------+
                               |
              +----------------+----------------+
              |                |                |
              v                v                v
       +-------------+  +-------------+  +-------------+
       | Perception  |  | Inspection  |  | Task Planner|
       | RGB-D / 3D  |  | Condition   |  | VLM / Rules |
       +------+------+  +------+------+  +------+------+
              |                |                |
              +----------------+----------------+
                               |
                               v
                    +----------------------+
                    | Task Executive       |
                    | State Machine        |
                    | Action Validation    |
                    +----------+-----------+
                               |
                               v
                    +----------------------+
                    | Manipulation         |
                    | Motion / Gripper     |
                    +----------+-----------+
                               |
                               v
                    +----------------------+
                    | Independent Verifier|
                    | Grasp / Placement    |
                    +----------+-----------+
                               |
                    +----------+-----------+
                    |                      |
                 SUCCESS                FAILURE /
                    |                  UNCERTAIN
                    v                      v
              Complete task        +---------------+
                                   | Recovery      |
                                   | Re-observe /  |
                                   | Retry / Abort |
                                   +---------------+

      Simulation and sensor interface provide observations and
      simulated robot state to the relevant components.
```

## 4. Component Responsibilities

### 4.1 Simulation and Sensor Interface

Responsibilities:

- Load the MuJoCo world and robot model.
- Advance simulation physics.
- Expose camera observations and depth.
- Expose simulated joint and gripper state.
- Provide ground-truth state for evaluation only.

Ground-truth simulator state must not accidentally leak into the operational perception or verification path if the experiment is intended to test visual verification. The evaluation harness may access ground truth separately to score outcomes.

### 4.2 Perception

Responsibilities:

- Receive RGB and depth observations.
- Detect or segment the target object.
- Associate depth values with the object region.
- Estimate 3D position in the camera frame.
- Transform the estimate into the robot base frame when the transform is available.
- Publish measurement quality and timestamp information.

The first implementation should use one camera and one segmentation approach. Additional cameras and more advanced models are deferred.

### 4.3 Inspection

Responsibilities:

- Assess the defined visual condition classes.
- Produce `PASS`, `DEFECT`, or `UNCERTAIN`.
- Retain the evidence used for the decision.
- Avoid converting low-confidence observations into definitive pass decisions.

The initial inspection task should use a small controlled defect taxonomy. Synthetic visual defects must be clearly identified as simulated data.

### 4.4 Task Planner

Responsibilities:

- Interpret the task request and inspection context.
- Select an action from a fixed allowlist.
- Return a structured task proposal.

The VLM is optional in the first end-to-end baseline. A deterministic rule-based planner should exist so that the manipulation and verification pipeline can be developed independently of model latency or output instability.

The VLM must not generate raw joint commands, arbitrary coordinates, executable code or unrestricted ROS calls.

### 4.5 Task Executive

Responsibilities:

- Maintain the workflow state.
- Validate proposed actions.
- Check target identifiers and allowed transitions.
- Initiate manipulation actions.
- Handle timeouts and cancellation.
- Route results to verification.

The task executive is the authority that decides whether a proposed high-level action is valid for the current state.

### 4.6 Manipulation

Responsibilities:

- Accept validated manipulation goals.
- Plan or request robot motion.
- Execute approach, grasp, lift, transport and release stages.
- Report execution status and relevant telemetry.

The initial project should reuse established robot-control and motion-planning capabilities where practical. It should not attempt to invent a general-purpose motion planner.

### 4.7 Independent Verifier

Responsibilities:

- Define expected postconditions for an action.
- Gather post-action observations.
- Check whether the object is held, moved or placed as intended.
- Return `SUCCESS`, `FAILURE` or `UNCERTAIN`.
- Provide reason codes and evidence.

The verifier must use evidence independent of the command-completion flag. For example, a grasp check may combine object displacement, object visibility and gripper state. A placement check may evaluate object location relative to the destination region.

Care is required to avoid circular verification: the same erroneous estimate used to command an action should not be the sole evidence used to declare that action successful.

### 4.8 Recovery Manager

Responsibilities:

- Receive verifier outcomes.
- Select a bounded response.
- Request re-observation when evidence is insufficient.
- Retry only when the current state makes retry appropriate.
- Abort when the state is unsafe or cannot be determined.
- Record recovery reason and result.

Recovery policies should initially be deterministic and easy to test. A VLM may later recommend a high-level recovery option, but deterministic validation remains mandatory.

### 4.9 Evaluation and Fault Injection

Responsibilities:

- Configure reproducible scenarios.
- Inject controlled faults.
- Record random seeds and scenario parameters.
- Collect ground truth for scoring.
- Calculate metrics and generate reports.

The evaluation harness must distinguish operational system inputs from ground-truth scoring data.

## 5. Data Flow

A typical inspection cycle is:

1. The simulation publishes camera observations and simulated sensor data.
2. Perception detects the component and estimates its 3D position.
3. Inspection evaluates the component's visual condition.
4. The task planner proposes an allowlisted action.
5. The task executive validates the proposal and current workflow state.
6. Manipulation executes the validated goal.
7. The verifier checks the resulting scene and gripper state.
8. The recovery manager handles failure or uncertainty.
9. The evaluation component records the outcome and metrics.

## 6. Communication Model

When ROS 2 is available, use communication primitives according to their semantics:

| Communication | Intended use |
|---|---|
| Topics | Sensor streams, detections, status and diagnostics |
| Services | Short request/response operations |
| Actions | Long-running operations with feedback and cancellation |

Logical interfaces should be defined before ROS-specific message files are created.

## 7. Coordinate Frames

The current system documents the implemented Milestone 4 3-DOF frames and conventions (camera and gripper frames will be added in later milestones):

- `world`: MuJoCo simulation world frame (`+X` forward toward table, `+Y` lateral left, `+Z` vertical up, ground plane at `Z = 0`).
- `robot_base`: fixed cylindrical base at `(-0.10, 0, 0.18)` m with `base_visual` spanning `Z = 0.0..0.36` m.
- `yaw_turret`: rotating turret at local `(0, 0, 0.18)` m (`(-0.10, 0, 0.36)` m world) carrying `base_yaw_joint` (`axis="0 0 1"`, `[-3.1416, 3.1416]` rad, `damping="4"`, `kp="120"`). Positive base yaw rotates the entire arm's local `+X` axis toward world `+Y`.
- `upper_arm`: mounted on `yaw_turret` at local `(0, 0, 0.18)` m (`(-0.10, 0, 0.54)` m world) with `shoulder_joint` (`axis="0 1 0"`, `[-1.5708, 1.5708]` rad, `damping="2"`, `kp="80"`).
- `forearm`: mounted on `upper_arm` at local `(0.45, 0, 0)` m with `elbow_joint` (`axis="0 1 0"`, `[-2.0944, 2.0944]` rad, `damping="2"`, `kp="60"`).
- `tool_tip`: MuJoCo site at local `(0.40, 0, 0)` m on `forearm` (`0.45` m upper arm + `0.40` m forearm = `0.85` m total arm reach).
- Local-to-world relationship: for radial planar reach $r = L_1\cos q_1 + L_2\cos(q_1 + q_2)$ and vertical offset $z_{\text{rel}} = -L_1\sin q_1 - L_2\sin(q_1 + q_2)$, world position is $X = x_{\text{base}} + r\cos q_0$, $Y = y_{\text{base}} + r\sin q_0$, $Z = z_{\text{shoulder}} + z_{\text{rel}}$. The 3 DOF position `tool_tip` in $(X, Y, Z)$ without independent 3D orientation control.

## 7A. Milestone 4 Implemented Manipulation Foundation

Milestone 4 extends `src/manipulation/` and `config/simulation.yaml` from 2-DOF planar motion to 3-DOF spatial XYZ positioning (still without gripper, perception, or ROS 2 dependencies):

- **Kinematics (`src/manipulation/kinematics.py`)**: `ForwardKinematics` reads joint limits and addresses dynamically for `("base_yaw_joint", "shoulder_joint", "elbow_joint")`. `InverseKinematicsSolver` implements iterative Damped Least Squares (DLS) using the $3 \times 3$ translational site Jacobian from `mujoco.mj_jacSite()`, solving $(\mathbf{J}^\top \mathbf{J} + \lambda^2 \mathbf{I}) \Delta\mathbf{q} = \mathbf{J}^\top \mathbf{e}$ via `np.linalg.solve()`, clamping steps to `max_step_rad` and all three joint limits, validating solutions with FK, and using yaw-aligned fallback seeds (`atan2(dy, dx)`) when starting from singular configurations.
- **Collision Checking (`src/manipulation/collision_checker.py`)**: `CollisionChecker` inspects `data.contact` in full 3D across arbitrary base yaw rotations (`upper_arm_link`, `forearm_link`, `base_visual` vs `table_top` and `table_leg_*`, plus self-collision) and cross-checks robot capsules against all 5 table boxes via exact 3D capsule-to-box signed distance.
  - **Documented Exclusions:** `base_column` uses `contype="0" conaffinity="0"` as a purely visual shoulder riser rotating with `yaw_turret`; `base_visual <-> ground` and `table_leg_* <-> ground` are static mounting contacts classified under `other_contacts`; `upper_arm_link <-> forearm_link` is filtered by MuJoCo parent-child rules.
  - **Limitations:** Static configuration checking evaluates start/goal poses and active simulation states; intermediate path safety relies on step-by-step contact checks during `move_to_rad` rather than pre-computed continuous swept-volume planning.
- **Controller (`src/manipulation/controller.py`)**: `RobotController` validates limits for all three joints/actuators, interpolates smooth cosine-eased trajectories, supports optional step-by-step collision abort, and reports tracking telemetry. `yaw_turret`, `upper_arm`, and `forearm` use `gravcomp="1"`.
- **Workspace Analysis (`src/manipulation/workspace.py`)**: Samples discrete grids across all three arm joint ranges, classifies geometric task-box reachability separately from collision-free safety, exports CSV, and generates optional 3D Matplotlib plots.

## 7B. Milestone 5 Gripper, Contact Mechanics, and Independent Verification

Milestone 5 extends the 3-DOF arm with physical object manipulation without perception, cameras, or ROS 2 dependencies:

- **Parallel-Jaw Gripper (`simulation/models/inspection_cell.xml`, `src/manipulation/gripper.py`)**: `gripper_base` is attached at `pos="0.30 0 0"` on `forearm` with `tool_tip` centred between the finger pads (`pos="0.10 0 0"` on `gripper_base`, preserving `0.40 m` forearm reach). Two opposing slide joints (`left_finger_joint` along `+Y`, `right_finger_joint` along `-Y`, `0..0.045 m` each, `damping="8"`) are summed via `gripper_tendon` (`0.0..0.090 m` total opening width), centred symmetrically by an `<equality><joint>` constraint (`polycoef="0 1 0 0 0"`), and driven by `<position name="gripper_motor" tendon="gripper_tendon" kp="600" forcerange="-40 40"/>`.
- **Contact & Friction Model**: Visual housings (`gripper_palm_vis`, `left_finger_vis`, `right_finger_vis`) have `contype="0" conaffinity="0"`, separate from collision pads (`left_finger_pad`, `right_finger_pad`) and dynamic objects (`part_block`, `part_cylinder`, `part_small_block`), which use `condim="4"` (sliding + torsional friction), `friction="1.2 0.01 0.001"`, `solref="0.008 1"`, and `solimp="0.95 0.99 0.001"` so objects are held physically via normal force and Coulomb/torsional friction rather than kinematic attachment or teleportation.
  - **Contact/Friction Limitations:** MuJoCo uses soft penalty/convex contact compliance (`solref`/`solimp`) and point/patch contacts; heavy off-centre payloads can still induce torsional micro-slip, and `gravcomp="1"` cancels arm link mass but not carried object weight (requiring sufficient shoulder/elbow stiffness `kp=200`/`140`).
- **Independent Verification (`src/manipulation/verification.py`, `src/verification/__init__.py`)**:
  - `GraspVerifier` never checks `GripperController` command success flags. Instead it evaluates opposing finger contacts (`left_finger_pad` and `right_finger_pad`), lifted object height gain (`>= min_lift_gain_m` with no `table_top` support contact), `tool_tip`-to-object distance, and non-collapsed jaw width to classify `GRIPPER_CLOSED_EMPTY`, `OBJECT_CONTACTED`, `OBJECT_GRASPED`, or `OBJECT_DROPPED`.
  - `PlacementVerifier` checks release separation (`carried_by_gripper == False`), support contact with `table_top`, settled linear speed (`<= settled_speed_tolerance_m_s`), and destination XY/Z errors to return `PLACEMENT_SUCCESS`, `PLACEMENT_FAILED`, or `PLACEMENT_UNCERTAIN`.
- **Pick-and-Place & Fault Injection (`src/manipulation/pick_and_place.py`, `src/manipulation/fault_injection.py`)**: `PickAndPlaceExecutor` runs approach $\to$ descend $\to$ close $\to$ settle $\to$ lift $\to$ `GraspVerifier` $\to$ transport $\to$ `GraspVerifier` $\to$ lower $\to$ release $\to$ retreat $\to$ `PlacementVerifier`, and supports 5 reproducible fault modes (`MISSED_GRASP`, `INSUFFICIENT_CLOSURE`, `LOW_FRICTION_SLIP`, `TRANSPORT_DROP`, `WRONG_DESTINATION`).

## 7C. Milestone 6 Overhead RGB-D Perception and Geometric Localisation

Milestone 6 adds calibrated RGB-D sensing and non-AI 3D object localisation in `src/perception/` without introducing ML detectors, VLMs, wrist cameras, or ROS 2 dependencies:

- **Overhead Sensor (`simulation/models/inspection_cell.xml`, `src/perception/camera.py`)**: Fixed pinhole camera `overhead_rgbd_camera` mounted in `worldbody` at `(0.55, 0.0, 1.45)` m with `quat="1 0 0 0"` and `fovy="52"` overlooking `table_top` (`Z = 0.35` m; vertical working distance `1.10` m). `RGBDCamera` wraps a persistent `mujoco.Renderer` (`640 x 480`, offscreen `<global offwidth="1280" offheight="720"/>`) supporting context-managed cleanup, RGB capture (`uint8`), metric depth capture (`float32` metres + range/finite mask), and `(H, W, 2)` `(objid, objtype)` segmentation capture.
- **Calibration & Optical-to-World Convention (`src/perception/calibration.py`, `src/perception/transforms.py`)**:
  - `CameraIntrinsics` computes `fx = fy = (H / 2) / tan(fovy / 2) = 492.073` px and principal point `(cx, cy) = (319.5, 239.5)` px from `model.cam_fovy` (after checking `model.cam_projection` is perspective).
  - MuJoCo `data.cam_xmat` encodes the OpenGL camera frame (`+X` right, `+Y` up, `-Z` forward), whereas OpenCV pinhole back-projection operates in (`+X` right, `+Y` down, `+Z` forward). `CameraExtrinsics` converts via `R_world_opt = R_mj @ diag(1, -1, -1)` to produce `T_world_camera` and `T_camera_world`.
- **Metric Depth, Back-Projection & Point Clouds (`src/perception/depth.py`, `src/perception/back_projection.py`, `src/perception/point_cloud.py`)**: MuJoCo 4.0 `Renderer.enable_depth_rendering()` uses reversed-Z (`mjDEPTH_ZEROFAR`) internally and outputs metric metres; `depth.py` provides `get_clip_planes_m()`, `ndc_to_metric_depth()`, range/NaN sanitisation (`[0.10, 3.00]` m), and `TURBO` colormaps without mutating raw depth arrays. `generate_point_cloud()` back-projects strided valid pixels into either `camera_optical_frame` or `world`.
- **Non-AI Geometric Localisation & Failure Checks (`src/perception/localisation.py`)**: `GeometricLocaliser` extracts foreground geom pixels from MuJoCo segmentation, rejects `OUT_OF_VIEW` (`0` px), `INVALID_DEPTH`, `OCCLUDED_OR_PARTIAL` (`< min_object_pixels = 25`), and `DEPTH_DISCONTINUITY` (intra-mask 90th–10th depth percentile spread `> 0.15` m), filters top-face pixels (`>= z_95 - 0.006` m) to remove perspective side-wall bias, and infers `z_center = 0.5 * (z_top + table_surface_z_m)` strictly from camera geometry and configured table height (ground truth is only used post-hoc for error telemetry).
- **Camera-Guided Pick-and-Place (`scripts/vision_guided_pick_demo.py`)**: Commands the arm to unobstructed observation angles (`observe_arm_angles_deg: [90.0, -45.0, 60.0]`), captures synchronised RGB-D + segmentation, validates workspace bounds (`task_bounds.contains`) and maximum localisation error (`<= 0.05` m), and executes `PickAndPlaceExecutor.execute(..., estimated_object_xyz=...)` using only the camera-estimated coordinates.
- **Known Limitations:** On macOS CGL, MuJoCo logs `ARB_clip_control unavailable while mjDEPTH_ZEROFAR requested, depth accuracy will be limited`; measured table-center depth accuracy at `1.10` m remains sub-millimetre (`1.1000` m), though far-range accuracy beyond workspace bounds is uncalibrated. Localisation relies on unobstructed overhead line-of-sight (`observe_arm_angles_deg`) and simulator geom segmentation prior to Milestone 7 learned perception.

## 8. Deployment and Platform Strategy

Primary development hardware is an Apple Silicon Mac M4 with 16 GB unified memory.

Initial development will evaluate native MuJoCo and Python execution. Native ROS 2 compatibility must be verified for the required packages before it is treated as a fixed dependency.

NVIDIA-specific TensorRT is not part of the native Mac deployment path. If required later, NVIDIA deployment can be evaluated on a separate compatible Linux machine. On Apple Silicon, Core ML or compatible ONNX Runtime execution may be investigated, subject to model support and measured benefit.

## 9. Testing Strategy

- **Unit tests:** geometry, schema validation, state transitions, verifier logic and recovery decisions.
- **Integration tests:** communication between perception, executive, manipulation and verifier.
- **Simulation tests:** complete inspection and sorting scenarios.
- **Fault tests:** occlusion, pose changes, depth corruption, failed grasp and incorrect placement.
- **Regression tests:** fixed scenarios and seeds to detect behaviour changes.

## 10. Key Risks

| Risk | Mitigation |
|---|---|
| Native ROS 2 package incompatibility on macOS | Validate a small native ROS 2 proof of concept before committing |
| Simulation and robot model complexity | Start with a minimal validated robot model |
| Unreliable synthetic defect data | Define limited defect classes and document synthetic-data limitations |
| VLM latency or invalid output | Keep deterministic planner fallback and strict action validation |
| False verification | Use independent evidence and ground-truth scoring |
| Scope expansion | Defer mobile navigation, extra models and hardware deployment |
