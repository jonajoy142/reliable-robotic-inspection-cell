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

**Current stage:** Project foundation and architecture definition.

Implementation, experimental results and benchmark figures will be added as they are completed and validated.

## License

To be determined.