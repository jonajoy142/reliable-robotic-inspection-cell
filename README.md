# Reliable Vision-Guided Precision Placement Cell

A MuJoCo-simulated 6-DOF cell that places a machined bracket into a fixture at sub-millimetre tolerance, using calibrated pose uncertainty, a deterministic behavior tree with bounded recovery, a QP/CBF safety envelope and force-guarded insertion. Simulation only; no physical-robot claims.

![tests](https://img.shields.io/badge/tests-176%20passing-brightgreen) ![scope](https://img.shields.io/badge/scope-simulation%20only-blue)

![Demo Video Placeholder](docs/assets/demo_preview.gif)
<!-- TODO: drop the ~60 s split-screen MuJoCo + HUD capture at docs/assets/demo_preview.gif (the image link above is a placeholder). -->

## Architecture

```mermaid
flowchart LR
    P[Perception<br/>RGB-D + SE2 fit] --> E[Fixed-lag filter<br/>sigma, residual]
    E --> G{EKF Gate}
    G --> B[Behavior tree<br/>reobserve / recalibrate / regrasp / stop]
    B --> C[QP + CBF<br/>impedance insertion]
    C --> T[(Live telemetry<br/>HUD + JSONL)]
    G --> T
    B --> T
```

## Headline results (MuJoCo simulation)

| Metric | Result | Evidence |
|---|---|---|
| Fixture-target error (perception) | 1.661 → **0.088 mm** | M14 Phase A, `benchmarks/m14_phase_a_results.json` |
| 6-DOF placement, aligned, 0.5 mm clearance | **10/10** (Wilson 95 % [72.25, 100]), N = 10 seeds | `benchmarks/m14_phase_c_results.json` |
| Pose fusion, 0.7 mm noise, 20 seeds | RMS 1.138 → **0.692 mm** (1 → 4 observations) | `benchmarks/m20_covariance_results.json` |
| Insertion peak force at 7 mm lateral error | 12.0 → **6.1 N** (stiff → compliant; single deterministic run) | `benchmarks/m21_insertion_results.json` |
| Fault matrix | 6 scenarios: nominal, noise, occlude, slip succeed (3 via recovery); drift and jam end in `FAILED_SAFE_STOP` by design | [BENCHMARKS §5](docs/BENCHMARKS.md) |

Randomised-yaw 0.5 mm placement is 8/10 [49.02, 94.33]; its gain over the previous stage is not statistically separated. See [BENCHMARKS](docs/BENCHMARKS.md) for caveats.

## Quickstart

```bash
python3 -m unittest discover                                                   # 176 tests
python3 experiments/run_m22_live_demo.py --headless --scenario noise --hud     # noise -> reobserve -> success
python3 experiments/run_m22_live_demo.py                                       # interactive HUD (TTY): n d s o j c q
python3 experiments/run_m21_insertion_benchmark.py                             # stiff vs compliant insertion
python3 tools/wilson_ci.py                                                     # CIs from saved M12 results
```

Scenarios: `nominal`, `noise`, `occlude`, `drift`, `slip`, `jam`. Requires MuJoCo and (for rendering) an OpenGL context.

## Documentation

* [Architecture](docs/ARCHITECTURE.md): frames, behavior tree, recovery taxonomy, module layout.
* [Methods and safety](docs/METHODS_AND_SAFETY.md): SE(2) fit and covariance, fusion, QP + CBF, impedance and monitors.
* [Benchmarks](docs/BENCHMARKS.md): methodology, error budget, fusion, insertion, fault matrix.
* [Roadmap](docs/ROADMAP.md): status, gaps, physical validation and ROS 2 / C++ plans.

## Scope

All results hold only inside this MuJoCo simulation under its simplified optics, contact and noise models. Not validated on hardware; no certified-accuracy or aerospace-process claim is made.
