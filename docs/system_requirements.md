# System Requirements

## 1. Purpose

This document defines the initial functional and non-functional requirements for the Reliable Vision-Guided Robotic Inspection and Manipulation project.

Requirements are intentionally scoped to a simulation-based demonstrator. They will be revised as implementation constraints and measured baselines become known.

## 2. System Boundary

The system includes:

- Simulation and sensor generation.
- Object perception and 3D localisation.
- Component inspection.
- High-level task selection and validation.
- Manipulation task execution.
- Independent outcome verification.
- Recovery, fault injection and experiment logging.

The initial system does not include a mobile robot base or physical industrial hardware.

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
