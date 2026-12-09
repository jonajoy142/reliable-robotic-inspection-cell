# Architecture

Simulation-only (MuJoCo) vision-guided fixture placement with deterministic, inspectable decision logic. No learned execution control.

## 1. Pipeline

```mermaid
flowchart LR
    CAM[Overhead RGB-D] --> LOC[BracketLocaliser<br/>SE2 Gauss-Newton + covariance]
    LOC --> FIL[Fixed-lag information filter<br/>sigma, n_obs]
    FIL --> GATE{Gate<br/>sigma vs clearance<br/>marker residual vs drift}
    GATE -->|ok| BT[Behavior tree]
    GATE -->|noisy / missing| RO[reobserve]
    GATE -->|drift| RC[recalibrate]
    RO --> LOC
    RC --> LOC
    BT --> QP[QP + CBF controller]
    QP --> IMP[Impedance insertion<br/>wrench + slip monitors]
    IMP --> VER[Fixture verifier<br/>ground truth, mm / deg]
    BT --> TEL[(Telemetry stream<br/>ring buffer + JSONL)]
    IMP --> TEL
    GATE --> TEL
```

## 2. Coordinate frames

Five named rigid frames (`src/perception/frames.py`, `InspectionFrameTree`). The marker is rigidly tied to the fixture, so camera or mounting drift is observable without reading simulator ground truth.

```mermaid
flowchart LR
    B[robot_base] -- "T_base_camera (calibrated)" --> C[camera]
    C -- "marker detection" --> M[reference_marker]
    M -- "T_fixture_marker (known)" --> F[fixture]
    B -. "T_base_component (grasp)" .-> P[component]
    P -. "placed into" .-> F
```

Fixture target = `T_world_base · fixture_from_camera_marker(T_camera_marker)`; the marker sits 110 mm from the fixture origin, so marker yaw error is amplified by the lever arm (the dominant source in the error budget, see [BENCHMARKS](BENCHMARKS.md)).

## 3. Behaviour tree and recovery taxonomy

`Mission = Sequence[PerceiveWithRecovery, GraspWithRecovery, Transit, PlaceWithRecovery, Verify]`, wrapped as `Root = Fallback[Mission, SafeStop]`. Recovery is *structure* (Fallback chains guarded by conditions on a blackboard fault), with every retry budget bounded.

```mermaid
stateDiagram-v2
    [*] --> Perceive
    Perceive --> Grasp: gate ok
    Perceive --> Reobserve: fault missing / noisy
    Reobserve --> Perceive: budget 3
    Perceive --> Recalibrate: fault drift
    Recalibrate --> Perceive: budget 1
    Grasp --> Regrasp: missed grasp
    Regrasp --> Grasp: budget 1
    Grasp --> Transit
    Transit --> Place
    Place --> Verify: seated
    Place --> PutBack: slip
    PutBack --> Perceive: budget 1
    Place --> SAFE_STOP: jam / excess force
    Verify --> SUCCESS
    Verify --> SAFE_STOP: outside gate
    Perceive --> SAFE_STOP: budget exhausted
    Grasp --> SAFE_STOP: budget exhausted
```

| Decision | Trigger | Action |
|---|---|---|
| continue | σ ≤ clearance budget, marker residual ≤ 1 mm | proceed |
| reobserve | `missing` / `noisy` | re-acquire from observe pose; filter fuses, σ shrinks ~1/√n |
| recalibrate | marker residual > drift threshold | re-zero estimator once; the calibrated reference is *not* updated, so persistent drift still ends in a stop |
| regrasp | lift gain below threshold | release, re-perceive, grasp again (1×) |
| replace (slip) | in-hand slip > 2 mm / 4° during insertion | put part back at pick spot, re-perceive, re-grasp, re-place (1×) |
| `FAILED_SAFE_STOP` | jam / force limit, exhausted budget, verify failure | open gripper, log reason, no success claimed |

## 4. Module boundaries

```text
src/
  perception/       camera, calibration, frames, BracketLocaliser (SE2 fit + covariance), fixed-lag filter
  task_execution/   bt.py (engine), blackboard.py, fixture_tree.py (mission + recovery), cell_ops.py (adapter to the cell)
  manipulation/     kinematics/IK, controller, gripper, collision, qp_controller.py (QP + CBF), compliance.py (impedance, wrench, slip)
  telemetry/        stream (frames, ring, JSONL), fault_injector, recorder, hud, scenarios
  application/      FixtureTaskCell (MuJoCo cell assembly), legacy inspection cell
  verification/ inspection/ recovery/   verifiers, records, M12-era fault policy
experiments/        benchmark + demo runners      tools/   wilson_ci.py, check_determinism.py
tests/              unit/ integration/ system/    benchmarks/   saved JSON/CSV behind every number
```

`task_execution.fixture_tree` depends only on the `FixtureOps` protocol, so the whole tree is unit-tested against scripted fakes; `CellOps` is the single adapter to MuJoCo.

## 5. Why a deterministic BT with analytic covariance

* **Inspectable:** every decision is a node in a trace; telemetry records the blackboard state that caused it.
* **Bounded:** each recovery has an explicit budget and a terminal `FAILED_SAFE_STOP`; no policy can loop or act outside the QP/CBF envelope.
* **Calibrated uncertainty, not a learned score:** σ comes from `Σ = σ_r²(JᵀJ)⁻¹` of the same fit that produces the pose, and gates a physical tolerance (the clearance budget) directly.
* **Testable:** 189 unit/integration tests run each failure branch deterministically; a learned end-to-end policy would offer neither the branch coverage nor the safety argument.
* **Limits:** the covariance is optimistic (adjacent pixels correlated) and is a *relative* indicator; all evidence is simulation. See [METHODS_AND_SAFETY](METHODS_AND_SAFETY.md) and [ROADMAP](ROADMAP.md).
