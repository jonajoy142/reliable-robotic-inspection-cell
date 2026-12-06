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

**Current stage:** **Milestones 1–12.2 Implemented & Validated (`65` passing tests, `10`-seed / `140`-trial benchmark)** — 3-DOF MuJoCo inspection cell with `1280 x 960` overhead RGB-D sensing, `YOLO11n-seg` multi-object 3D localisation, 5-shape random-location `CrackCNN` defect classification, camera-only `DetectionValidator`, independent `GraspVerifier` & `PlacementVerifier`, collision-aware approach width & placement clearance planning, bounded fault recovery, structured `InspectionRecord` audit logs, and validated Baseline-vs-Proposed reliability benchmarks (`Validation: PASSED`).

> **Start here for the full plain-language & deep technical guide:** [`docs/COMPLETE_SYSTEM_AND_RELIABILITY_GUIDE.md`](docs/COMPLETE_SYSTEM_AND_RELIABILITY_GUIDE.md)

### Implemented Capabilities

- **3-DOF arm, parallel-jaw gripper, 6 parts & 3 sorting bins** ([`simulation/models/inspection_cell.xml`](simulation/models/inspection_cell.xml), [`config/simulation.yaml`](config/simulation.yaml)): Base at `(-0.100, 0.000, 0.180) m`, shoulder pivot at `Z = 0.540 m`, reach `0.850 m` (`L1 = 0.450 m`, `L2 = 0.400 m`), symmetric `gripper_tendon` (`0.000..0.090 m`), `6` dynamic `freejoint` parts (`part_block`, `part_block_2`, `part_cylinder`, `part_cylinder_2`, `part_small_block`, `part_small_block_2`), `3` 3-slot bins (`pass_bin` `(0.270, 0.305) m`, `defect_bin` `(0.450, 0.305) m`, `uncertain_bin` `(0.630, 0.305) m`), and `overhead_rgbd_camera` (`1280 x 960 px`, `fovy = 52.000°`, `fx = fy = 984.146 px`).
- **RGB-D perception, YOLO segmentation & 5-shape defect CNN** (`src/perception/`): Pinhole calibration, OpenGL-to-OpenCV optical transform, `[0.100, 3.000] m` depth sanitisation, vectorised back-projection, fine-tuned `yolo11n-seg` (`mps` GPU, `Box mAP@50 = 1.000`, `Mask mAP@50 = 1.000`), `CrackCNN` (`100.000%` test accuracy across `line`, `l_shape`, `cross`, `branch`, and `chip` defects at random surface locations), and procedural randomiser ([`defect_randomiser.py`](src/perception/defect_randomiser.py)).
- **Independent verification, validation & structured records (M10)** (`src/inspection/`, `src/verification/`, `src/manipulation/verification.py`): Camera-only `DetectionValidator` (confidence `>= 0.250`, bin-zone exclusion, height check, duplicate IoU `< 0.450`), `enforce_inspection_safety_policy()` (`UNCERTAIN` never elevated to `PASS`), `GraspVerifier` + `PlacementVerifier`, and JSON/CSV `InspectionRecord` audit trails.
- **Fault injection, bounded recovery & M12.2 10-seed benchmarks** (`src/recovery/`, `src/application/`, [`experiments/run_reliability_experiments.py`](experiments/run_reliability_experiments.py)): `ReliableInspectionRunner` comparing identically seeded `baseline` vs `proposed` modes across `4` perception faults + `5` manipulation faults (`10` seeds, `140` trials, automated `validate_experiment_integrity()` check) with collision-aware adaptive approach width & placement clearance (`>= 4.5–6.0 mm` planning margins), bounded retries (`max_pick_retries = 2`, `max_reobserve_attempts = 1`), and `FAILED_SAFE_STOP` guarantees (**`100.000%`** task/placement success on `nominal_randomised`, `false_positive_bin`, `missed_detection`, and `localisation_offset`, vs `98.333%` / `80.000%` / `81.667%` / `0.000%` baseline, plus **`60.000%`** vs `0.000%` on `low_friction_slip` clutter).

> **Note:** ROS 2 middleware nodes (`interfaces/`, `launch/`) and Agentic LLM task planning (`src/task_planning/`) are architectural placeholders planned for subsequent milestones.

### Quick Start (macOS / `.venv_cv`)

```bash
# Run complete automated test suite (65 unit, integration, and system tests)
# Note: offscreen MuJoCo rendering tests require an active macOS OpenGL/CGL context
./.venv_cv/bin/python -m unittest discover -s tests -v

# Check MuJoCo XML joints and 6 dynamic objects
./.venv_cv/bin/python scripts/check_model.py

# Run 6-part YOLO + CrackCNN verified sorting (interactive macOS viewer)
./.venv_cv/bin/mjpython scripts/yolo_vision_guided_pick_demo.py

# Run randomised 6-part sorting (random poses + 5-shape random cracks) with JSON records
./.venv_cv/bin/python scripts/yolo_vision_guided_pick_demo.py --headless --randomise --seed 7 --report benchmarks/latest_run.json

# Run M12.2 10-seed Baseline vs Proposed reliability benchmarks, integrity check & plot
./.venv_cv/bin/python experiments/run_reliability_experiments.py
```

## License

To be determined.