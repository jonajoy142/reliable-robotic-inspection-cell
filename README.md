# Reliable Vision-Guided Robotic Inspection and Manipulation Cell

Today, this repository implements a MuJoCo-simulated vision-guided inspection and sorting cell with RGB-D perception, `YOLO11n-seg` 3D localisation, synthetic `CrackCNN` defect routing, physical grasp/placement verification, and bounded recovery. Looking forward, the project evolves this testbed into **calibration-aware, vision-guided precision positioning**, quantifying error budgets and reference-marker degradation monitoring before hardware deployment.

---

## Status

- **Domain:** **Simulation only** (MuJoCo physics `dt = 0.002 s`; no physical robot validation exists yet).
- **Automated Tests:** **`84` passing** via `unittest` (`55` unit, `23` integration, `6` system; macOS offscreen `RGBDCamera` tests require an active OpenGL/CGL context).
- **Milestones:** **`M13.5` Complete** (built on `M12.2` and `M13`): shared 6-DOF robot include (`simulation/models/robot_6dof_arm.xml`) integrated identically across Task 1 (`sorting_task_6dof.xml`, `config/sorting_6dof.yaml`) and Task 2 (`fixture_task_6dof.xml`, `config/fixture_m13.yaml`), full 6D pose IK with collision-free wrist tilt relaxation (`PickAndPlaceExecutor`), dynamic placed-part and carried-geom `CollisionChecker`, preserved 3-DOF baselines (`--arm 3dof` default), `8` shared-platform/dynamic-collision tests, and 140-trial 3-DOF vs. 6-DOF Task 1 comparison achieving `60/60` on `nominal_randomised`, `false_positive_bin`, and `missed_detection` and `7/10` on `low_friction_slip` ([`docs/M13_5_SHARED_6DOF_REPORT.md`](docs/M13_5_SHARED_6DOF_REPORT.md)). Ready to begin **`M14`**.

---

## Implemented Capabilities

| Capability | Evidence | Status |
|---|---|---|
| 3-DOF + yaw arm, parallel-jaw gripper, 6 dynamic parts, 3 sorting bins | `simulation/models/inspection_cell.xml`, `config/simulation.yaml`, `tests/unit/test_model_and_config.py` | Implemented (Sim) |
| Forward kinematics, DLS inverse kinematics, cosine trajectory control | `src/manipulation/kinematics.py`, `controller.py`, `tests/unit/test_kinematics.py`, `tests/integration/test_controller_execution.py` | Implemented (Sim) |
| Collision checking (contact buffer, capsule-box, planning clearance margin) & workspace grid | `src/manipulation/collision_checker.py`, `workspace.py`, `benchmarks/workspace_analysis.csv`, `tests/unit/test_collision_checker.py` | Implemented (Sim) |
| Calibrated overhead RGB-D (`1280 x 960`) & pinhole 3D back-projection | `src/perception/camera.py`, `calibration.py`, `transforms.py`, `depth.py`, `back_projection.py`, `tests/unit/test_perception_math.py` | Implemented (Sim) |
| Geometric non-AI localiser & `YOLO11n-seg` 3D part localisation (`mps`) | `src/perception/localisation.py`, `yolo_localisation.py`, `runs/segment/runs/segment/inspection_v1/weights/best.pt` | Implemented (Sim) |
| Synthetic crack randomiser & `CrackCNN` defect routing (`PASS`/`DEFECT`/`UNCERTAIN`) | `src/perception/defect_randomiser.py`, `crack_inspector.py`, `models/crack_classifier/best.pt` | Implemented (Sim only) |
| Independent grasp/placement verifiers, camera validation, safety quarantine, JSON/CSV records | `src/manipulation/verification.py`, `src/inspection/`, `src/verification/policy.py`, `tests/unit/test_inspection_and_verification.py` | Implemented (Sim) |
| 4 perception + 5 manipulation fault injectors & bounded recovery runner (`baseline` vs `proposed`) | `src/recovery/`, `src/manipulation/fault_injection.py`, `src/application/inspection_cell.py`, `tests/integration/test_m11_fault_recovery.py` | Implemented (Sim) |
| Adaptive approach width & collision-aware placement, repeatability verification & Wilson CIs (`M12.2`) | `tests/unit/test_m12_2_reliability_improvements.py`, `experiments/run_reliability_experiments.py`, `tools/{wilson_ci.py,check_determinism.py}`, `docs/M12_2_{FAILURE_ANALYSIS,LITERATURE_NOTE}.md` | Implemented (Sim) |
| 6-DOF fixture cell, 5-frame SE(3) tree, RGB-D `BracketLocaliser`, `FixturePlacementVerifier` & arm reachability gate (`M13`) | `simulation/models/fixture_task_{3dof,6dof}.xml`, `config/fixture_m13.yaml`, `src/perception/{frames,bracket_localisation}.py`, `src/manipulation/fixture_verification.py`, `src/application/fixture_task.py`, `tests/{unit/test_m13_6dof_kinematics_and_frames,integration/test_m13_fixture_positioning}.py`, `benchmarks/m13_fixture_results.json` | Implemented (Sim) |
| Shared 6-DOF robot include unified across Task 1 (defect sorting) & Task 2 (fixture placement), 6D pose IK + tilt relaxation + dynamic collision checking (`M13.5`) | `simulation/models/{robot_6dof_arm,sorting_world_common,sorting_task_6dof}.xml`, `config/sorting_6dof.yaml`, `src/manipulation/{collision_checker,pick_and_place}.py`, `tests/{unit/test_m13_5_dynamic_collision,integration/test_shared_6dof_platform}.py`, `benchmarks/task1_6dof_reliability_results.json` | Implemented (Sim) |
| ROS 2 wrapper (`interfaces/`, `launch/`), C++ module, CI, physical robot, LLM/VLM controller | Empty `interfaces/`, `launch/`, `.github/workflows/`, `src/task_planning/__init__.py` | Not found / Planned |

---

## Measured Simulation Results (`10` Seeds, `140` Trials)

Exact counts from `benchmarks/reliability_results.json` and `benchmarks/reliability_summary.csv` at `HEAD` (`c57b89f`), with 95% Wilson confidence intervals computed via `tools/wilson_ci.py` (historical `m12.1` commit `21b256a` rates shown where `M12.2` code changed outcomes). Note that `10`-trial conditions carry wide binomial intervals.

| Scenario | Mode | `k / N` (`c57b89f`) | Task Rate (`95% Wilson CI`) | Recovery `k / N` (`95% Wilson CI`) | `m12.1` Ref (`21b256a`) |
|---|---|---:|---|---|---:|
| `nominal_randomised` | `baseline` | `59/60` | `98.333%` (`[91.145%, 99.705%]`) | `N/A` | `59/60` (`98.333%`) |
| `nominal_randomised` | `proposed` | `60/60` | `100.000%` (`[93.983%, 100.000%]`) | `N/A` | `59/60` (`98.333%`) |
| `false_positive_bin` | `baseline` | `48/60` | `80.000%` (`[68.218%, 88.171%]`) | `N/A` | `46/60` (`76.667%`) |
| `false_positive_bin` | `proposed` | `60/60` | `100.000%` (`[93.983%, 100.000%]`) | `N/A` | `59/60` (`98.333%`) |
| `missed_detection` | `baseline` | `49/60` | `81.667%` (`[70.080%, 89.442%]`) | `N/A` | `49/60` (`81.667%`) |
| `missed_detection` | `proposed` | `60/60` | `100.000%` (`[93.983%, 100.000%]`) | `10/10` (`100.000% [72.247%, 100.000%]`) | `59/60` (`98.333%`) |
| `localisation_offset` | `baseline` | `0/10` | `0.000%` (`[0.000%, 27.753%]`) | `N/A` | `0/10` (`0.000%`) |
| `localisation_offset` | `proposed` | `10/10` | `100.000%` (`[72.247%, 100.000%]`) | `10/10` (`100.000% [72.247%, 100.000%]`) | `10/10` (`100.000%`) |
| `low_friction_slip` | `baseline` | `0/10` | `0.000%` (`[0.000%, 27.753%]`) | `N/A` | `0/10` (`0.000%`) |
| `low_friction_slip` | `proposed` | `6/10` | `60.000%` (`[31.267%, 83.182%]`) | `6/10` (`60.000% [31.267%, 83.182%]`) | `5/10` (`50.000%`) |
| `persistent_missed_grasp` | `baseline` | `0/10` | `0.000%` (`[0.000%, 27.753%]`) | `N/A` | `0/10` (`0.000%`) |
| `persistent_missed_grasp` | `proposed` | `0/10` | `0.000%` (`[0.000%, 27.753%]`) | `0/10` (`0.000% [0.000%, 27.753%]`) | `0/10` (`0.000%`) |
| `uncertain_glare` | `baseline` | `10/10` | `100.000%` (`[72.247%, 100.000%]`) | `N/A` (`0` false `PASS`) | `10/10` (`100.000%`) |
| `uncertain_glare` | `proposed` | `10/10` | `100.000%` (`[72.247%, 100.000%]`) | `N/A` (`0` false `PASS`) | `10/10` (`100.000%`) |

- **Verified cause of `false_positive_bin` `baseline` change (`46/60 -> 48/60`):** Comparing per-seed JSON records shows `raw_07_small_block` (`seed=7`) and `raw_07_cylinder` (`seed=47`) had identical detected coordinates in both runs. In `c57b89f`, `PickAndPlaceExecutor` added an unconditional vertical retreat after `PLACE_DESCEND` failure (`src/manipulation/pick_and_place.py`), which cleared the arm above `pass_bin` after the prior `raw_05`/`raw_06` tracking abort rather than grazing `pass_bin_right` on the next pick.
- **Standalone perception metrics:** `TODO: confirm` — held-out `test`-split metrics quoted in older learning docs lack a saved JSON/CSV evaluation artifact (`runs/segment/.../results.csv` logs `val` metrics only).

---

## Known Limitations

- **Low-friction slip limits (`6/10` in `proposed`):** In `benchmarks/reliability_results.json`, `seeds 27, 47, 57, 97` remain unrecoverable under the 3-DOF + yaw cell (`seed=27` rests `1.6 cm` from `uncertain_bin_front`, `seed=47` exits `task_bounds`, `seed=57` drops directly inside `defect_bin`, `seed=97` exits `0.850 m` reach) and halt via `FAILED_SAFE_STOP`.
- **`M12.1` `uncertain_bin` overhang & nominal placement (`seed=57`):** `baseline` still fails `59/60` on `seed=57` due to `forearm_link` grazing `uncertain_bin_left`/`defect_bin_right` at slot `(0.630, 0.365) m`; `c57b89f` mitigates this in `proposed` via inner-slot fallback (`(0.630, 0.245)`). See [`docs/M12_2_FAILURE_ANALYSIS.md`](docs/M12_2_FAILURE_ANALYSIS.md).
- **Unvalidated synthetic data & physics models:** `YOLO11n-seg`, `CrackCNN`, camera depth noise, and contact friction (`mu=0.020`) are synthetic MuJoCo models, never calibrated or validated against physical hardware or real surface defects.

---

## Project Direction

Future milestones shift focus from multi-bin sorting to **calibration-aware vision-guided precision positioning**: picking a generic machined bracket and placing it onto a fixture across controlled clearances (`M13`), quantifying how hand-eye calibration residual, camera drift, depth noise, pose error, and kinematics contribute to failure (`M14`), validating camera-shift measurement on physical imagery (`M14.5`), comparing pose estimators (`M15`), and adding deterministic reference-marker monitoring (`M16`), ROS 2/C++/CI (`M17`), and a final benchmark (`M18`). See [`docs/PROJECT_VISION.md`](docs/PROJECT_VISION.md) and [`docs/MILESTONES.md`](docs/MILESTONES.md).

---

## Roadmap Summary

| ID | Focus | Status |
|---|---|---|
| `M1–M12.1` | MuJoCo cell, kinematics, collision/workspace, RGB-D, YOLO, `CrackCNN`, verification, fault recovery, 10-seed benchmark | Implemented (`m12.1` tag at `21b256a`) |
| `M12.2` | Root-cause failures, adaptive placement/width, determinism check, Wilson CIs, failure note, literature check | Implemented (`Sim`) |
| `M13` | Precision fixture task, 6-DOF model & IK, 5 coordinate frames, ground-truth verifier, arm reachability gate (`docs/M13_FIXTURE_REPORT.md`) | Implemented (`Sim`) |
| `M13.5` | Shared 6-DOF platform across Task 1 (defect sorting) & Task 2 (fixture placement), 6D pose IK, dynamic collision checking (`docs/M13_5_SHARED_6DOF_REPORT.md`) | **Implemented (`Sim`)** |
| `M14 / M14.5` | Simulated calibration/drift error budget (`M14`); webcam + marker-board shift validation (`M14.5`) | Planned |
| `M15–M16` | Conventional vs. learned pose estimation (`M15`); deterministic reference-marker monitor (`M16`) | Planned |
| `M17–M18` | Thin ROS 2 wrapper, C++ parity module, CI (`M17`); reproducible final benchmark & report (`M18`) | Planned |

---

## How to Run

```bash
# 1. Verify MuJoCo XML joint and 6-object topology
./.venv_cv/bin/python scripts/check_model.py

# 2. Run all 80 automated unit, integration, and system tests (requires macOS CGL for offscreen rendering)
./.venv_cv/bin/python -m unittest discover -s tests -v

# 3. Verify repeat-seed determinism & compute 95% Wilson CIs from saved benchmark JSON
./.venv_cv/bin/python tools/check_determinism.py --seeds 7 57
./.venv_cv/bin/python tools/wilson_ci.py

# 4. Run 6-part sorting cell interactively on macOS (--arm 3dof default, or --arm 6dof) or headlessly
./.venv_cv/bin/mjpython scripts/yolo_vision_guided_pick_demo.py --arm 6dof
./.venv_cv/bin/python scripts/yolo_vision_guided_pick_demo.py --arm 3dof --headless --randomise --seed 7 --report benchmarks/latest_run.json

# 5. Run 10-seed (140-trial) Task 1 reliability benchmark (--arm 3dof default or --arm 6dof)
./.venv_cv/bin/python experiments/run_reliability_experiments.py --arm 6dof

# 6. Run M13 245-query workspace check, interactive fixture demo, and 40-trial fixture benchmark
./.venv_cv/bin/python experiments/evaluate_6dof_workspace.py
./.venv_cv/bin/mjpython scripts/fixture_6dof_demo.py --arm 6dof --seed 7
./.venv_cv/bin/python experiments/run_m13_fixture_experiments.py
```

---

## Repository Layout

```text
reliable-robotic-inspection-cell/
├── config/          # simulation.yaml (note: sorting.destinations differs from policy.py bins)
├── src/             # application/, inspection/, manipulation/, perception/, recovery/, verification/, task_planning/ (empty)
├── scripts/         # Verified demo & diagnostic entrypoints
├── experiments/     # Dataset generation, training & M12 benchmark runner
├── tools/           # Statistical utilities (wilson_ci.py)
├── simulation/      # inspection_cell.xml (scenarios/, worlds/ empty)
├── tests/           # unit/ (51), integration/ (23), system/ (6)
├── benchmarks/      # reliability_results.json, reliability_summary.csv, comparison plots, workspace CSV
├── docs/            # PROJECT_VISION.md, MILESTONES.md, system/ADRs, learning/
├── interfaces/      # Empty ROS 2 msg/srv/action placeholders
├── launch/          # Empty ROS 2 launch placeholder
└── .github/         # Empty workflows/ placeholder
```

---

## Reproducibility

- **Seeds & Conditions:** `experiments/run_reliability_experiments.py` defaults to `10` fixed RNG seeds `[7, 17, 27, 37, 47, 57, 67, 77, 87, 97]` with `randomise=True` across all `7` scenarios.
- **Environment:** Apple Silicon (M4) macOS with `./.venv_cv/bin/python` (`Python 3.11`, `mujoco`, `torch` `mps`, `ultralytics`). Legacy `.venv/` is retained (`TODO: confirm` exact package diff).
- **Determinism:** Checked in [`tools/check_determinism.py`](tools/check_determinism.py) across `seeds 7, 47, 57`: repeated runs on Apple Silicon M4 produced `0.0e+00` MuJoCo `qpos` diff, `0 px` `YOLO11n-seg` (`mps`) mask XOR, `0.000000 m` 3D XYZ diff, and `0.000000` `CrackCNN` prob diff. See [docs/M12_2_FAILURE_ANALYSIS.md](docs/M12_2_FAILURE_ANALYSIS.md).

---

## Scope & Honesty Statement

All results above apply **only inside this MuJoCo simulation under its simplified optics, lighting, geometry, and noise/fault models**. This repository does **not** claim physical robot validation, aerospace accuracy, formal safety certification, or an LLM/VLM autonomous execution controller.
