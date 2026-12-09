# Roadmap and Status

Status labels: **Done** (implemented, tested, simulation), **Partial**, **Planned**, **Out of scope**. Everything below is simulation-only unless stated.

## Completed core (176 passing tests)

| Area | Status | Notes |
|---|---|---|
| MuJoCo cell, 3-DOF and shared 6-DOF arm, IK, collision, workspace analysis | Done | M1–M13.5 |
| RGB-D perception, YOLO11n-seg localiser, synthetic CrackCNN sorting, M12 fault-recovery benchmark with Wilson CIs | Done | secondary capability; synthetic-data limits apply |
| Precision fixture task: 5-frame tree, ground-truth verifier, error-budget reduction 1.661 → 0.088 mm perception, 0.869 → 0.350 mm placement | Done | M13–M14 |
| Behavior-tree execution with bounded recovery and `FAILED_SAFE_STOP` | Done | M19 |
| Covariance-aware metrology and fixed-lag fusion | Done | M20 |
| QP + CBF safe motion; impedance insertion with wrench/slip guards | Done | M21 |
| Live telemetry, fault injector, ANSI HUD, 6-scenario demo | Done | M22 |
| Deterministic drift decision (marker residual → recalibrate / stop) inside the BT gate | Partial | works in simulation; a standalone monitor with its own evaluation is the open part of M16 |

## Next

| Item | Plan | Status |
|---|---|---|
| **M14.5 physical check** | Webcam + printed AprilTag/ChArUco board: measure whether a deliberate camera shift is detected by the marker-residual metric. Camera-only; no physical arm. Reported separately from simulation curves. | Planned |
| **M15 pose-estimator comparison** | Classical CAD registration vs. the current Gauss-Newton fit vs. one learned estimator, equal N, Wilson CIs. | Planned |
| **M17 integration** | Thin ROS 2 wrapper (tf2 for the 5 frames), matched C++17 hot-path module (covariance / QP row assembly) with parity tests, GitHub Actions CI running the unit suite. `interfaces/`, `launch/`, `.github/workflows/` are placeholders today. | Planned |
| **M18 freeze** | One-command benchmark, short report, recorded demo. | Planned |

## Known gaps

* No physical-robot validation; contact, friction, depth noise and optics are simulator models.
* Wrench is simulator ground truth for fixture contacts, not a modelled F/T sensor.
* Compliance limits force but does not centre the part; capture-boundary outcomes are sensitive.
* M20–M22 benchmarks are single deterministic runs (no CIs); fixture benchmarks use N = 10, so CIs are wide.
* Interactive HUD keyboard path is not covered by automated tests (the renderer and headless scenarios are).

## Post-freeze / deferred

Low-cost physical arm validation; advisory-only VLM verifier (never issues control decisions); shelf-slot target; low-friction slip research beyond the current 6/10 bound. LLM/VLM execution control and certified-accuracy claims are out of scope.
