# Reliable Vision-Guided Robotic Inspection and Manipulation

<p align="center">
  <strong>Simulation-Based Physical AI | Robotics | Computer Vision | Reliability Engineering</strong>
</p>

<p align="center">
  <em>Building a robot that can perceive, inspect, manipulate, verify, and recover.</em>
</p>

---

## Overview

Reliable Vision-Guided Robotic Inspection and Manipulation is a simulation-based robotics engineering project focused on developing an autonomous inspection cell for industrial components.

The system integrates RGB-D perception, 3D object localisation, visual inspection, task-level AI planning, and robotic manipulation.

Beyond executing predefined actions, the system is designed to independently verify whether intended physical tasks have succeeded and handle failures through controlled re-observation, recovery, or safe termination.

The project uses a modular architecture to investigate reliability across the complete perception-to-action pipeline.

## Problem Statement

Vision-guided robotic systems must coordinate several interdependent capabilities:

- Recognising and segmenting objects from camera observations.
- Estimating object positions in three-dimensional space.
- Assessing the condition of inspected components.
- Selecting appropriate task-level actions.
- Executing manipulation tasks.
- Verifying whether the intended physical outcome occurred.

Failures can arise from perception errors, inaccurate localisation, object movement, unsuccessful grasps, or incorrect placement.

A command reporting successful execution does not necessarily mean that the intended physical task was completed.

This project investigates how independent state verification and fault-aware recovery can improve the reliability of vision-guided robotic inspection and manipulation.

## Engineering Question

**Can independent visual state verification and fault-aware recovery improve the reliability of vision-guided robotic inspection and manipulation under perception and execution disturbances?**

## Project Objectives

1. Develop an RGB-D-based perception pipeline for object detection and 3D localisation.
2. Implement visual inspection of industrial components.
3. Integrate constrained vision-language task selection.
4. Execute robotic pick-and-place operations in simulation.
5. Implement independent grasp and placement verification.
6. Develop fault-aware recovery and safe-abort mechanisms.
7. Evaluate system reliability through reproducible fault-injection experiments.

## Proposed System Architecture

The system is organised into seven functional components:

| Component | Responsibility |
|---|---|
| Simulation and Sensors | Simulated robot, environment, cameras and physical interactions |
| Perception | Object detection, segmentation, depth processing and 3D localisation |
| Inspection | Component condition assessment and defect classification |
| Task Planning | High-level task selection and action validation |
| Manipulation | Robot motion, grasping and placement |
| Verification | Independent assessment of actual task outcomes |
| Recovery and Evaluation | Failure handling, fault injection and performance measurement |

ROS 2 will provide communication between robotics components through topics, services and actions.

MuJoCo will provide the initial physics simulation environment.

## Technology Stack

| Area | Proposed Technologies |
|---|---|
| Programming | Python, C++ |
| Robotics Middleware | ROS 2 |
| Physics Simulation | MuJoCo |
| Computer Vision | OpenCV, YOLO Segmentation |
| 3D Perception | RGB-D, Camera Geometry, TF2 |
| Task Planning | Vision-Language Models |
| Manipulation | MoveIt 2 / compatible simulation control |
| Testing | pytest, ROS 2 integration testing |
| Development | Git, Docker where applicable |
| Evaluation | Fault Injection, Benchmarking and Experiment Tracking |

The initial development environment targets Apple Silicon. Hardware-specific optimisation will be evaluated separately.

## Reliability and Evaluation

The project will evaluate both normal operation and controlled failure scenarios.

Planned scenarios include:

- Camera occlusion.
- Object displacement after localisation.
- Depth measurement corruption.
- Failed grasp or dropped object.
- Incorrect or incomplete placement.

Planned evaluation metrics include:

- 3D localisation error.
- Inspection classification performance.
- Task completion rate.
- False-success rate.
- Failure detection recall.
- Recovery success rate.
- Recovery latency.
- End-to-end task execution time.

All reported performance claims will be supported by reproducible experiments.

## Development Roadmap

| Phase | Focus |
|---|---|
| 1 | Development environment and simulation |
| 2 | RGB-D perception and 3D localisation |
| 3 | Visual inspection and manipulation |
| 4 | Task planning and execution verification |
| 5 | Fault injection and recovery |
| 6 | Benchmarking, optimisation and documentation |

## Scope and Limitations

The initial implementation is a simulation-based engineering demonstrator.

It does not claim:

- Production deployment on a physical industrial robot.
- Certified aerospace inspection capability.
- Formal safety guarantees.
- Novelty of established perception or manipulation algorithms.

The initial system uses a fixed robotic inspection cell. Mobile navigation is outside the initial scope.

## Repository Structure

```text
reliable-robotic-inspection-cell/
├── docs/             # Architecture, requirements and decisions
├── src/              # Application and robotics modules
├── interfaces/       # ROS 2 messages, services and actions
├── simulation/       # Robot models, worlds and scenarios
├── config/           # Configuration files
├── launch/           # System launch configurations
├── tests/            # Unit, integration and system tests
├── benchmarks/       # Evaluation and performance results
├── scripts/          # Development and experiment utilities
└── README.md
```

## Development Status

**Current stage:** Milestone 6 — Simulated overhead RGB-D camera, pinhole calibration & extrinsics, metric depth & back-projection, world-frame point-cloud reconstruction, non-AI geometric object localisation with failure detection, and vision-guided pick-and-place implemented and tested.

### Implemented Capabilities (Milestones 1–6)

- **3-DOF arm + parallel-jaw gripper model** (`simulation/models/inspection_cell.xml`): fixed base at `(-0.10, 0, 0.18)` m, `base_yaw_joint` (`±180°`, `kp=160`, `damping=5`), `shoulder_joint` (`±90°`, `kp=200`, `damping=4`), `elbow_joint` (`±120°`, `kp=140`, `damping=3`), `gravcomp="1"`, symmetric slide fingers (`left_finger_joint`, `right_finger_joint`, `0..0.045` m each) coupled via `gripper_tendon` + equality constraint and driven by `gripper_motor` (`kp=600`, `forcerange="-40 40"`, `0.0..0.090` m width), 3 dynamic test objects (`part_block`, `part_cylinder`, `part_small_block`) with `freejoint` and `condim="4"` contact friction, plus `overhead_rgbd_camera` (`pos="0.55 0.0 1.45"`, `quat="1 0 0 0"`, `fovy="52"`) and offscreen buffer `offwidth="1280" offheight="720"`.
- **Configuration & model loader** (`src/manipulation/config.py`, `src/perception/camera_config.py`, `config/simulation.yaml`): centralised paths, arm/gripper/object metadata, controller tolerances, IK solver parameters, pick-and-place offsets, collision geom exclusions, and RGB-D `perception` parameters (`640x480`, depth `[0.10, 3.00]` m, `observe_arm_angles_deg: [90.0, -45.0, 60.0]`).
- **Arm & gripper controllers** (`src/manipulation/controller.py`, `src/manipulation/gripper.py`): limit-checked, cosine-eased trajectory execution in SI units for the 3-DOF arm and symmetric parallel-jaw gripper.
- **3D kinematics & collision checking** (`src/manipulation/kinematics.py`, `src/manipulation/collision_checker.py`): MuJoCo-backed 3D forward kinematics (`mj_forward`), DLS inverse kinematics (`mj_jacSite` + `np.linalg.solve`), 3D robot-table/self collision detection, and 3D workspace analysis (`src/manipulation/workspace.py`).
- **Physical pick-and-place & independent verification** (`src/manipulation/pick_and_place.py`, `src/manipulation/objects.py`, `src/manipulation/verification.py`, `src/manipulation/fault_injection.py`): full approach -> descend -> grasp -> lift -> transport -> place -> release -> retreat execution, with independent physical grasp verification (`GRIPPER_CLOSED_EMPTY`, `OBJECT_CONTACTED`, `OBJECT_GRASPED`, `OBJECT_DROPPED`), placement verification (`PLACEMENT_SUCCESS`, `PLACEMENT_FAILED`, `PLACEMENT_UNCERTAIN`), and 5 reproducible fault scenarios.
- **Overhead RGB-D perception & geometric localisation** (`src/perception/`): pinhole intrinsics (`CameraIntrinsics`), MuJoCo OpenGL-to-OpenCV optical extrinsics (`CameraExtrinsics`), metric depth conversion and validation (`depth.py`), persistent offscreen `RGBDCamera`, vectorized pixel-to-3D back-projection (`back_projection.py`), world-frame RGB-D point-cloud generation (`point_cloud.py`), non-AI `GeometricLocaliser` achieving `< 2 mm` localisation error across all three table parts, and explicit failure checks (`OUT_OF_VIEW`, `INVALID_DEPTH`, `OCCLUDED_OR_PARTIAL`, `DEPTH_DISCONTINUITY`).

> **Note:** YOLO object detection, learned visual inspection, VLM task planning, ROS 2 integration, wrist camera, and automated retry/recovery policies are **not yet implemented** and belong to later milestones.

### Quick Start (macOS / `.venv`)

```bash
# Run complete automated test suite (49 unit, integration, and system tests)
# Note: offscreen MuJoCo rendering tests require an active macOS OpenGL/CGL context
.venv/bin/python -m unittest discover -s tests -t . -v

# Run Milestone 1-5 checks and demos (headless)
.venv/bin/python scripts/check_model.py
.venv/bin/python scripts/gripper_demo.py --headless
.venv/bin/python scripts/pick_and_place_demo.py --headless
.venv/bin/python scripts/fault_injection_demo.py

# Run Milestone 6 RGB-D perception, calibration, point-cloud, localisation & vision-pick demos
.venv/bin/python scripts/camera_rgb_demo.py
.venv/bin/python scripts/camera_depth_demo.py
.venv/bin/python scripts/camera_calibration_demo.py
.venv/bin/python scripts/point_cloud_demo.py
.venv/bin/python scripts/object_localisation_demo.py
.venv/bin/python scripts/vision_guided_pick_demo.py --headless --object part_block

# Launch interactive MuJoCo passive viewer (macOS requires mjpython; stays open until closed)
.venv/bin/mjpython scripts/gripper_demo.py
.venv/bin/mjpython scripts/pick_and_place_demo.py --object part_block
.venv/bin/mjpython scripts/vision_guided_pick_demo.py --object part_block
.venv/bin/mjpython scripts/fault_injection_demo.py --fault TRANSPORT_DROP
```

## License

To be determined.