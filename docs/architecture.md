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

The initial system should document at least:

- `world`: simulation world frame.
- `base_link`: robot base frame.
- `camera_link`: camera body frame.
- `camera_optical_frame`: camera optical convention.
- `tool0` or equivalent: robot tool frame.

The project must explicitly document axis conventions, units, transform direction and timestamp alignment. A frame name in a message is not sufficient; the corresponding transform must exist and be validated.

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
