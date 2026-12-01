# System Requirements

## 1. Purpose

This document defines the initial functional and non-functional requirements for the Reliable Vision-Guided Robotic Inspection and Manipulation project.

Requirements are intentionally scoped to a simulation-based demonstrator. They will be revised as implementation constraints and measured baselines become known.

## 2. System Boundary

The complete target system includes:

- Simulation and sensor generation.
- Object perception and 3D localisation.
- Component inspection.
- High-level task selection and validation.
- Manipulation task execution.
- Independent outcome verification.
- Recovery, fault injection and experiment logging.

The initial system does not include a mobile robot base or physical industrial hardware.

### Current Implementation Status (Milestones 1–6)

Currently implemented and verified in `src/manipulation/`, `src/perception/`, `src/verification/`, `scripts/`, `config/simulation.yaml`, and `tests/`:

- **FR-001 (implemented):** Reproducible 3-DOF + parallel-jaw gripper inspection-cell simulation with three dynamic test objects and overhead RGB-D camera in MuJoCo (`simulation/models/inspection_cell.xml`), interactive `mjpython` viewer, smooth position control, 3D FK/IK, collision checking, and 3D workspace CSV/Matplotlib analysis.
- **FR-002 (implemented):** Calibrated overhead RGB rendering (`640x480` `uint8`, `fovy=52°`) via persistent `mujoco.Renderer` (`src/perception/camera.py`, `scripts/camera_rgb_demo.py`).
- **FR-003 (implemented):** Metric depth acquisition (`float32` metres), reversed-Z NDC conversion verification, finite/range sanitisation `[0.10, 3.00]` m, and separated visualisation colormapping (`src/perception/depth.py`, `scripts/camera_depth_demo.py`).
- **FR-004 & FR-005 (geometric baseline implemented):** Multi-part visual identification via MuJoCo segmentation, OpenGL-to-OpenCV optical transform calibration (`T_world_camera`), vectorized 3D back-projection, world-frame point-cloud reconstruction, non-AI `GeometricLocaliser` (`0.6`–`1.6` mm measured error against ground truth across all three parts), and uncertainty/failure checks (`OUT_OF_VIEW`, `INVALID_DEPTH`, `OCCLUDED_OR_PARTIAL`, `DEPTH_DISCONTINUITY`). Learned ML detection/segmentation remains planned for Milestone 7.
- **FR-009 (implemented with vision input):** Physical pick-and-place execution (`PickAndPlaceExecutor`) via contact and friction without object teleportation or fixed grasp attachments, operating either manually or from camera-derived 3D coordinates (`scripts/vision_guided_pick_demo.py`).
- **FR-010 & FR-011 (simulation-state baseline):** Independent grasp (`GraspVerifier`) and placement (`PlacementVerifier`) verification using physical contact, height, proximity, and velocity evidence separate from command completion flags (visual inspection verification remains for subsequent milestones).
- **FR-012 (manipulation & perception faults):** Reproducible manipulation faults (`MISSED_GRASP`, `INSUFFICIENT_CLOSURE`, `LOW_FRICTION_SLIP`, `TRANSPORT_DROP`, `WRONG_DESTINATION`) plus perception failure verification (out-of-view, occluded, invalid depth, error-threshold abort).
- **NFR-002 / NFR-003 / NFR-007:** Modular `src/manipulation/`, `src/perception/`, and `src/verification/` packages separated from YAML configuration (`config/simulation.yaml`), automated 49-test suite (`tests/`), and documented setup/run commands.

Learned object detection / visual condition inspection (`FR-006`), task planning/executive (`FR-007`–`FR-008`), autonomous recovery policies (`FR-013`), full benchmarking (`FR-014`), and wrist-camera integration (`FR-015`) remain planned for subsequent milestones.

## 3. Functional Requirements

| ID | Requirement | Priority | Verification |
|---|---|---|---|
| FR-001 | The system shall load a repeatable fixed inspection-cell simulation. | Must | Launch test |
| FR-002 | The simulation shall provide an RGB camera observation. | Must | Topic/image inspection or simulator test |
| FR-003 | The simulation shall provide depth data with documented units and invalid-value handling. | Must | Depth validation test |
| FR-004 | The perception component shall identify the target object in the image. | Must | Labelled scenario test |
| FR-005 | The perception pipeline shall estimate the target's 3D position in a documented frame. | Must | Ground-truth position comparison |
| FR-006 | The system shall produce an inspection outcome for the initial defined condition classes. | Must | Labelled inspection test |
| FR-007 | The task selector shall choose only from an allowlisted set of high-level actions. | Must | Schema and allowlist tests |
| FR-008 | The task executive shall validate a proposed action against the current task state. | Must | State-transition tests |
| FR-009 | The manipulation component shall execute a pick-and-place task in simulation. | Must | End-to-end scenario |
| FR-010 | The verifier shall independently assess whether a grasp succeeded. | Must | Injected grasp-failure test |
| FR-011 | The verifier shall independently assess whether placement succeeded in the intended destination. | Must | Wrong-bin and failed-release tests |
| FR-012 | The system shall support a bounded set of fault-injection scenarios. | Must | Scenario execution |
| FR-013 | The recovery manager shall support re-observation, bounded retry, and safe abort outcomes. | Must | Recovery state-machine tests |
| FR-014 | The system shall record experiment configuration, random seed, events and outcomes. | Must | Log completeness test |
| FR-015 | The system should support a wrist camera after the overhead-camera pipeline is validated. | Should | Integration test |
| FR-016 | The system may support a VLM-backed task selector with a deterministic fallback. | Could | Planner integration test |

## 4. Non-Functional Requirements

| ID | Requirement | Initial expectation | Verification |
|---|---|---|---|
| NFR-001 | Reproducibility | Same scenario configuration and seed should reproduce comparable initial conditions. | Repeated-run comparison |
| NFR-002 | Modularity | Perception, inspection, planning, execution and verification should have explicit interfaces. | Architecture and interface review |
| NFR-003 | Testability | Core logic should be testable without launching the full simulator. | Unit-test suite |
| NFR-004 | Observability | Important state transitions and failures should be logged with timestamps and task identifiers. | Log review |
| NFR-005 | Fault containment | Invalid planner output must not be passed directly to robot control. | Negative integration tests |
| NFR-006 | Resource suitability | Development should be feasible on an M4 Mac with 16 GB unified memory. | Resource profiling |
| NFR-007 | Maintainability | Dependencies, setup steps, configuration and module responsibilities must be documented. | Clean-environment setup review |
| NFR-008 | Safe failure behaviour | When the outcome cannot be verified, the system must report uncertainty or abort rather than silently declare success. | Failure-path tests |

## 5. Interfaces and Data Contracts

The following logical data contracts are expected. Exact ROS message definitions will be created after the initial data flow is validated.

### 5.1 Perception result

- Unique object identifier.
- Class or category.
- 2D mask or region reference.
- 3D position.
- Coordinate-frame identifier.
- Confidence and measurement-quality metadata.
- Observation timestamp.

### 5.2 Inspection result

- Object identifier.
- Inspection class: `PASS`, `DEFECT`, or `UNCERTAIN`.
- Defect category where applicable.
- Evidence or observation reference.
- Timestamp.

### 5.3 Task proposal

- Task identifier.
- Target object identifier.
- Allowlisted action enum.
- Relevant inspection result.
- Proposal source and timestamp.

### 5.4 Verification result

- Task identifier.
- Expected postcondition.
- Observed evidence.
- Status: `SUCCESS`, `FAILURE`, or `UNCERTAIN`.
- Reason code.
- Timestamp.

## 6. Safety and Failure Handling Requirements

This is a simulation demonstrator, not a certified safety system. Nevertheless, the software should follow conservative failure-handling principles:

- Never execute arbitrary model-generated code or ROS commands.
- Validate all task proposals against an allowlist and state machine.
- Apply timeouts to long-running operations.
- Bound retry counts.
- Distinguish failure from uncertainty.
- Do not report success without postcondition evidence.
- Log the reason for retry, abort or rejected action.

## 7. Evaluation Requirements

The evaluation should include a baseline configuration and a configuration with verification/recovery enabled.

Planned metrics:

- 3D localisation error.
- Inspection precision, recall and confusion matrix.
- Task completion rate.
- False-success rate.
- Failure-detection recall.
- False alarm rate.
- Recovery success rate.
- Recovery latency.
- End-to-end task duration.
- Invalid or unsafe action attempts.

The number of trials and confidence intervals should be reported. A small number of simulation trials cannot establish extremely low failure probabilities or formal safety guarantees.

## 8. Requirement Change Process

Requirement changes should be recorded in version control. Changes that alter project scope, interfaces, technology choices or evaluation methodology should include a short rationale in `docs/decisions/`.
