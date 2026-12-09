# Reliable Vision-Guided Precision Placement Cell

A MuJoCo-simulated 6-DOF cell that places a machined bracket into a fixture at sub-millimetre tolerance, using calibrated pose uncertainty, a deterministic behavior tree with bounded recovery, a QP/CBF safety envelope and force-guarded insertion. Simulation only; no physical-robot claims.

![tests](https://img.shields.io/badge/tests-201%20passing-brightgreen) ![scope](https://img.shields.io/badge/scope-simulation%20only-blue)

![Demo Video Placeholder](docs/assets/demo_preview.gif)
<!-- TODO: drop the ~60 s split-screen MuJoCo + HUD capture at docs/assets/demo_preview.gif (the image link above is a placeholder). -->

## Architecture

```mermaid
flowchart TB
    subgraph SENSE["Perception and estimation"]
        direction LR
        CAM["Overhead RGB-D camera"] --> FIT["SE(2) Gauss-Newton fit<br/>pose + covariance Σ = σr²(JᵀJ)⁻¹"]
        CAM --> MRK["Reference marker<br/>T_fixture_marker"]
        FIT --> FIL["Fixed-lag information filter<br/>σ shrinks ~1/√n"]
    end
    subgraph DECIDE["Deterministic decision layer (behavior tree)"]
        direction LR
        GATE{"Gate<br/>σ ≤ clearance budget?<br/>marker residual ≤ 1 mm?"}
        GATE -- "noisy / missing" --> REOBS["reobserve (≤3)"]
        GATE -- "drift" --> RECAL["recalibrate (≤1)"]
        GATE -- "ok" --> MISSION["Grasp → Transit → Place → Verify"]
        MISSION -- "missed grasp / slip" --> REGRASP["regrasp / put back (≤1)"]
        MISSION -- "jam, force, exhausted budget, verify fail" --> STOP(["FAILED_SAFE_STOP"])
    end
    subgraph ACT["Safe motion and contact"]
        direction LR
        QP["Resolved-rate QP<br/>joint limits + CBF: ḣ + αh ≥ 0"] --> IMP["Impedance insertion<br/>Z force regulation, XY compliance, spiral search"]
        IMP --> MON["Wrench + slip monitors"]
    end
    FIL --> GATE
    MRK --> GATE
    REOBS --> CAM
    RECAL --> CAM
    REGRASP --> CAM
    MISSION --> QP
    MON -- "abort: jam / slip" --> MISSION
    SENSE -.-> TEL
    DECIDE -.-> TEL
    ACT -.-> TEL
    TEL[("Live telemetry<br/>ring buffer, ANSI HUD, JSONL<br/>tick-synchronised fault injector")]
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

## Error budget: where the millimetres went

Stage-by-stage XY error of the 6-DOF placement, measured against simulator ground truth. Left: the M13 baseline (before any fix) shows the marker-to-fixture chain (1.661 mm) and the place controller (~1.0 mm) dominating. Right: how each fix (Phase A marker SE(2) fit, Phase B payload/controller trim, Phase C grasp/bracket SE(2)) removed them, taking randomised-yaw final XY from 2.86 to 0.35 mm.

![M13 baseline error budget](benchmarks/m14_baseline_error_budget.png)
![M14 precision progression](benchmarks/m14_phase_c_comparison.png)

Details, CIs and caveats (N = 10 per condition): [BENCHMARKS](docs/BENCHMARKS.md).

## Quickstart

Run from the repo root. `python3` = the project venv (`.venv_cv`). On macOS the live window needs `mjpython`.

```bash
# --- tests ---
python3 -m unittest discover                                                   # full suite (201 tests, ~4 min)

# --- Task 1: precision fixture insertion (bracket -> fixture, 0.5 mm clearance) ---
python3 experiments/run_m22_live_demo.py --headless --scenario nominal         # no window; prints outcome
python3 experiments/run_m22_live_demo.py --headless --scenario noise --hud     # noise -> reobserve -> success
python3 experiments/run_m22_live_demo.py --headless --scenario jam --jsonl out.jsonl   # export telemetry frames
python3 experiments/run_m22_live_demo.py                                       # interactive HUD (TTY): n d s o j c q
.venv_cv/bin/mjpython experiments/run_m22_live_demo.py --viewer --scenario nominal     # live MuJoCo window
.venv_cv/bin/mjpython experiments/run_m22_live_demo.py --viewer --scenario jam         # fault: safe stop
.venv_cv/bin/mjpython experiments/run_m22_live_demo.py --viewer --scenario nominal --cycles 2   # repeat the fixture task
python3 experiments/run_m21_insertion_benchmark.py                             # stiff vs compliant insertion

# --- Task 2: sorting (pick, inspect, place in PASS / DEFECT bin; separate scene) ---
.venv_cv/bin/mjpython experiments/run_m22_live_demo.py --viewer --task sorting                 # all 6 parts, seeded, 3 defective
.venv_cv/bin/mjpython experiments/run_m22_live_demo.py --viewer --task sorting --seed 3        # different poses / defects
.venv_cv/bin/mjpython experiments/run_m22_live_demo.py --viewer --task sorting --object part_cylinder --defect line   # one part
python3 experiments/run_m22_live_demo.py --headless --task sorting             # no window; one line per part
python3 experiments/run_reliability_experiments.py --arm 6dof                  # full sorting reliability benchmark (slow)

# --- other ---
python3 tools/wilson_ci.py                                                     # CIs from saved M12 results
```

Viewer options: `--speed S` (sim s per wall s, 0 = unpaced), `--motion-scale K` (stretch free-space moves; default 2 fixture / 3 sorting), `--no-hold` (exit when done instead of keeping the final pose on screen), `--cycle-pause S`. Sorting part names: `part_block`, `part_cylinder`, `part_small_block`, each also with `_2`; defect shapes: `line`, `l_shape`, `cross`, `branch`, `chip`.

Scenarios: `nominal`, `noise`, `occlude`, `drift`, `slip`, `jam`. Requires MuJoCo and (for rendering) an OpenGL context.

## Documentation

* [Architecture](docs/ARCHITECTURE.md): frames, behavior tree, recovery taxonomy, module layout.
* [Methods and safety](docs/METHODS_AND_SAFETY.md): SE(2) fit and covariance, fusion, QP + CBF, impedance and monitors.
* [Benchmarks](docs/BENCHMARKS.md): methodology, error budget, fusion, insertion, fault matrix.
* [Roadmap](docs/ROADMAP.md): status, gaps, physical validation and ROS 2 / C++ plans.

## Scope

All results hold only inside this MuJoCo simulation under its simplified optics, contact and noise models. Not validated on hardware; no certified-accuracy or aerospace-process claim is made.
