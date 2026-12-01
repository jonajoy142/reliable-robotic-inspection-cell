# ADR 0001: Initial Project Architecture and Platform

- **Status:** Proposed
- **Date:** 2026-12-01
- **Decision owners:** Project maintainer

## Context

The project aims to build a simulation-based vision-guided robotic inspection and manipulation system within a constrained development period.

The developer's primary machine is an Apple Silicon Mac M4 with 16 GB unified memory. There is no dedicated NVIDIA GPU available for the primary development workflow.

The project must support learning and demonstrating computer vision, 3D perception, robotics integration, manipulation, independent verification and fault-aware recovery.

## Decision Drivers

- Feasible development on the available Mac.
- Strong alignment with professional robotics software practices.
- Clear separation of responsibilities.
- Reproducible simulation and experiments.
- Avoidance of unnecessary infrastructure and model complexity.
- Ability to extend the project during a Master's programme.

## Decisions

### 1. Simulation-first development

Use MuJoCo as the initial physics simulation environment. Begin with a minimal fixed inspection cell and a simple robot model. Replace or extend the model only after the simulation and sensor pipeline are validated.

### 2. Python-first implementation

Use Python for initial perception, orchestration, geometry, evaluation and integration. Introduce C++ only for modules where performance, ecosystem compatibility or robotics integration provides a clear reason.

### 3. ROS 2 as the intended robotics middleware

Use ROS 2 concepts and interfaces for component communication. Native macOS compatibility for the required ROS 2 distribution and packages must be validated before the project depends on it. If a critical package cannot be supported natively, record the limitation and reassess the development environment rather than silently introducing incompatible dependencies.

### 4. Modular architecture

Separate perception, inspection, task planning, task execution, manipulation, verification, recovery and evaluation. Do not create a separate process or ROS package for every small helper by default. Package boundaries should follow stable interfaces and deployment needs.

### 5. Constrained AI planning

A VLM may propose high-level actions from a fixed allowlist. A deterministic task executive validates proposals against the current state. The VLM must not issue arbitrary joint commands, raw ROS calls or executable code.

A deterministic planner baseline will be maintained so the rest of the system can be evaluated independently of VLM behaviour.

### 6. Independent task verification

Task completion must be assessed using post-action evidence. Controller or action-server completion alone is insufficient to declare the physical task successful.

### 7. Fault-aware recovery

Recovery will initially be deterministic, bounded and testable. The system must support re-observation, an explicitly permitted retry, or safe abort when the outcome is uncertain or unsafe.

### 8. Platform-specific optimisation

The primary development target is Apple Silicon. NVIDIA TensorRT is not a required deliverable for this environment. Any later NVIDIA deployment will be treated as a separate target and benchmarked independently.

## Alternatives Considered

| Alternative | Reason not selected initially |
|---|---|
| Mobile robot cell | Adds navigation, localisation and base-arm coordination before the core manipulation workflow is proven |
| Multiple segmentation models | Adds integration complexity without an established need |
| VLM-generated low-level robot commands | Difficult to validate and unsafe as an execution architecture |
| Train a large VLM locally | Not justified by the 16 GB unified-memory constraint or initial project objective |
| Build custom motion planner | Reimplements mature robotics infrastructure |
| NVIDIA-only deployment | Not compatible with the primary development machine |

## Consequences

### Positive

- Smaller and more testable initial system.
- Clearer engineering contribution around verification and recovery.
- Development can begin on the available Mac.
- Deterministic baseline supports controlled evaluation.
- Architecture can be extended as requirements become clearer.

### Negative / Trade-offs

- Native ROS 2 compatibility may require investigation and package-specific adjustments.
- Mac inference performance may differ from NVIDIA deployment.
- Simulation results do not establish real-world performance.
- Some advanced robotics tools may be easier to use on supported Ubuntu/NVIDIA systems.

## Revisit Conditions

Revisit this decision if:

- Required ROS 2 packages cannot be built or run reliably on macOS.
- A physical robot becomes available.
- The project requires NVIDIA-specific inference.
- The initial fixed-cell workflow is complete and mobile manipulation becomes a justified extension.
