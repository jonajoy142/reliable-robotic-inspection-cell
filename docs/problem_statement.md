# Problem Statement

## 1. Context

Industrial inspection workflows commonly require an operator or automated system to identify a component, inspect its condition, decide whether it meets an acceptance criterion, and route it to the appropriate destination.

A vision-guided robotic inspection cell combines perception, decision-making and physical manipulation. Its outcome depends not only on whether individual models perform well, but also on whether the complete system coordinates those capabilities correctly.

This project will develop a simulation-based inspection cell to study that end-to-end workflow.

## 2. Problem

A robotic system may detect an object and generate a valid manipulation command without completing the intended physical task. Examples include:

- The estimated object position is inaccurate.
- The object moves after localisation.
- The gripper closes without securing the object.
- The object slips during transport.
- The object is released outside the intended bin.
- A camera observation is occluded or otherwise unreliable.

A controller or action server reporting that a command completed is not, by itself, evidence that the intended task outcome occurred.

The system therefore needs an independent way to assess the resulting scene state and decide whether to accept the outcome, gather another observation, attempt a bounded recovery, or stop.

## 3. Project Question

Can independent state verification and fault-aware recovery improve the reliability of a vision-guided robotic inspection and manipulation workflow under controlled perception and execution disturbances?

## 4. Scope of the Initial Demonstrator

The initial demonstrator will be a fixed robotic inspection cell in simulation. It will contain:

- A simulated robot arm and gripper.
- A work surface and a small set of industrial-style components.
- An overhead RGB-D camera; a wrist camera may be added after the core pipeline works.
- A perception pipeline for object detection/segmentation and 3D localisation.
- A simple inspection decision for a small, explicitly defined set of visual conditions.
- A constrained task selector.
- A manipulation execution interface.
- Independent grasp and placement verification.
- Controlled fault scenarios and experiment logging.

The initial task is to inspect a component and route it to an accepted or rejected destination. The project will begin with a small number of object types and controlled visual conditions.

## 5. Out of Scope Initially

The following are not required for the first complete demonstrator:

- Mobile navigation, SLAM or autonomous base movement.
- Physical robot deployment.
- Certified aerospace inspection.
- Formal safety certification or safety guarantees.
- Training a large vision-language model from scratch.
- A custom motion-planning algorithm.
- Multiple competing segmentation models.
- TensorRT-specific deployment on the Apple Silicon development machine.
- Claims of research novelty before a prior-art review and controlled comparison.

These may be reconsidered only when the core system is working and there is a clear reason to add them.

## 6. Proposed Contribution

The intended engineering contribution is an independent task-outcome verification and fault-aware recovery workflow.

The verifier will assess whether the observed scene is consistent with the expected post-action state. It should not rely solely on the planner's intention or the controller's completion response.

Depending on the evidence available, the system may:

1. Accept the task outcome.
2. Request another observation.
3. Request a bounded retry or recovery action.
4. Abort and report that the outcome could not be verified.

The project will compare system behaviour with and without verification/recovery under matched fault scenarios.

This is an engineering hypothesis to evaluate, not a claim that verification or recovery is a new research field.

## 7. Assumptions and Constraints

- Primary development machine: Apple Silicon Mac M4 with 16 GB unified memory.
- Initial implementation language: Python.
- Simulation: MuJoCo.
- Robotics middleware: ROS 2, subject to a native macOS compatibility validation.
- Development is time-constrained; the initial flagship build is planned around an approximately eight-week effort.
- Local inference models must be small enough for the available memory, or inference must use a remote API during development.
- Simulation results must be described as simulation results and not as evidence of physical deployment.

## 8. Success Criteria

The project will be considered a successful initial demonstrator when it can:

- Load a reproducible simulated inspection scene.
- Produce camera observations and depth data.
- Estimate a component's 3D location in a documented coordinate frame.
- Produce an inspection decision for the defined test conditions.
- Execute a pick-and-place task.
- Independently verify grasp and placement outcomes.
- Detect selected injected failures.
- Demonstrate a documented recovery or safe-abort response.
- Run repeatable experiments and report measured results, including limitations.

Numeric performance targets will be set after establishing a baseline and validating the measurement method.
