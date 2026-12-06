# Project Milestones — Completed History & Calibration-Aware Roadmap

**Current Repository State:** `HEAD` at `c57b89f` (`M12.2` **Partial**), simulation only (`65` automated `unittest` cases passing on macOS with CGL context).  
**Baseline Tag:** `m12.1` points to annotated commit `21b256a` (`61` tests).

---

## Part A. Completed & Partially Completed Milestones (`M1–M12.2`)

*(Reconstructed solely from `git log`, existing `src/` modules, `tests/`, `docs/`, and saved artifacts in `benchmarks/`.)*

- **`M0–M6` Foundations, 3-DOF Simulation, Manipulation, Verification Base & Overhead RGB-D Geometry — Implemented (Sim):**
  - *What was built:* Repository scaffold (`26bc42e`), docs (`78ce112`, `2474999`), 3-DOF + yaw arm & parallel-jaw gripper MuJoCo model (`simulation/models/inspection_cell.xml`), FK/DLS IK/controller, capsule-box collision checker, 3D workspace CSV/plot, independent grasp/placement verifiers, manipulation fault injector, pinhole RGB-D camera, OpenGL-to-OpenCV optical transform, and non-AI `GeometricLocaliser` (bundled together in `092288f` and `docs/system_requirements.md`; exact individual commit split for `M1–M6` is `TODO: confirm`).
  - *Evidence:* `092288f`, `src/manipulation/`, `src/perception/{camera,calibration,transforms,depth,back_projection,localisation,point_cloud}.py`, `tests/unit/test_{model_and_config,kinematics,controller,gripper,collision_checker,workspace,objects_and_verification,perception_math}.py`, `benchmarks/workspace_analysis.csv`.

- **`M7` Learned Object Segmentation & RGB-D Localisation — Implemented (Sim):**
  - *What was built:* Synthetic MuJoCo YOLO segmentation dataset pipeline (`experiments/generate_yolo_dataset.py`), fine-tuned `yolo11n-seg` weights (`mps`), and `YOLOSegmenter` / `YOLOLocaliser` running without simulator segmentation (`include_segmentation=False`).
  - *Evidence:* `9c9dbd6`, `c41685a`, `src/perception/yolo_localisation.py`, `runs/segment/runs/segment/inspection_v1/weights/best.pt`.

- **`M8` ROS 2 Middleware & Interfaces — Planned / Deferred to M17 (Not Implemented):**
  - *What exists:* Empty directories `interfaces/{msg,srv,action}/`, `launch/`, and `docs/learning/milestone_08_ros2_and_architecture/README.md` outline only.

- **`M9` Synthetic Visual Defect Classification (`CrackCNN`) & 6-Part Multi-Bin Sorting — Implemented (Sim, Synthetic Data Only):**
  - *What was built:* `CrackCNN` + `extract_component_crop` (`src/perception/crack_inspector.py`), crop-jitter augmentation (`9757868`), 5-shape random crack generator (`src/perception/defect_randomiser.py`, `8271d1e`), and 3-bin 6-part sorting cell (`pass_bin`, `defect_bin`, `uncertain_bin`). *(Note: `M10 Task Planner / VLM` documented in `docs/learning/milestone_10_task_planning_and_vlm/README.md` was skipped/left as empty `src/task_planning/__init__.py`.)*
  - *Evidence:* `9757868`, `8271d1e`, `src/perception/crack_inspector.py`, `defect_randomiser.py`, `models/crack_classifier/best.pt`.

- **`M10–M12.1` Camera Validation, Fault Recovery & 10-Seed Reliability Benchmark — Implemented (Sim, tag `m12.1` at `21b256a`):**
  - *What was built:* Camera-only `DetectionValidator` and vision IDs (`src/inspection/validation.py`), `InspectionRecord` JSON/CSV audit trails (`src/inspection/record.py`), `UNCERTAIN` quarantine safety policy (`src/verification/policy.py`), 4 perception faults + bounded recovery policy (`src/recovery/`), `ReliableInspectionRunner` (`src/application/inspection_cell.py`), and 10-seed (`140`-trial) comparative benchmark + integrity validator (`experiments/run_reliability_experiments.py`, `61` tests).
  - *Evidence:* `21b256a` (tag `m12.1`), `tests/unit/test_inspection_and_verification.py`, `test_m12_experiment_validation.py`, `tests/integration/test_m11_fault_recovery.py`, historical `21b256a:benchmarks/reliability_summary.csv`.

- **`M12.2` Root-Cause Failures, Adaptive Placement/Approach & Verification Gaps — Partial (`HEAD c57b89f` + `tools/wilson_ci.py`):**
  - *Completed on `HEAD` (`c57b89f` + `tools/wilson_ci.py`):* Added `finger_width_m` and `min_clearance_m` checks (`src/manipulation/collision_checker.py`), opt-in `adaptive_approach_width` and joint-space `adaptive_placement` with inner-slot bin fallback (`src/manipulation/pick_and_place.py`, `src/verification/policy.py`), table-safe release retreat and stationarity safe-stop guards (`src/application/inspection_cell.py`), `4` deterministic unit regression tests (`tests/unit/test_m12_2_reliability_improvements.py`, bringing suite to `65` tests), `tools/wilson_ci.py` for 95% Wilson intervals, and traced `false_positive_bin` `baseline` `46/60 -> 48/60` delta to shared vertical retreat cleanup in `c57b89f`.
  - *Remaining open in `M12.2` (see Part B below):* Repeat-seed determinism test (`YOLO` + `mps` vs. MuJoCo), formal 1-page failure-analysis note, and calibration-monitoring literature check.

---

## Part B. Open & Planned Milestones (`M12.2 Remaining` through `M18`)

### `M12.2` — Complete Failure Analysis, Determinism Verification, Confidence Intervals & Literature Check (Status: Partial)
- **Problem:** Simulation benchmark runs on Apple Silicon `mps` showed baseline drift (`46/60 -> 48/60` between `21b256a` and `c57b89f`), `10`-trial rows have wide statistical uncertainty, and `M12.1` left unresolved failures (`uncertain_bin` overhang, `low_friction_slip`, nominal placement).
- **Why it occurs:** `YOLO`/`mps` floating-point scheduling, coupled multi-part state across failed picks (`PLACE_DESCEND` exit posture), and unmodelled geometric margins create run-to-run sensitivity and clutter edge failures.
- **Work:**
  - Completed (`c57b89f`): tag `m12.1` at `21b256a`; resolve `uncertain_bin` overhang placement (`seed=57`) and `seed=37` bin-front approach collision; add `4` regression tests (`tests/unit/test_m12_2_reliability_improvements.py`); add `tools/wilson_ci.py`.
  - Remaining: run identical seeds twice under controlled `torch`/`YOLO` settings to isolate MuJoCo vs. `YOLO`/`mps` determinism; capture per-stage logging (detected vs. ground-truth pose, IK target vs. reached pose, gripper state, object pose after grasp/lift/transport/release, final vs. target) across failing cases classified cleanly as perception, tracking, slip, collision, or verifier error; complete triage summary of `uncertain_bin` and `low_friction_slip`; integrate Wilson CIs into experiment reports; complete calibration-monitoring literature check.
- **Deliverables:** One-page failure-analysis note (`docs/`), repeat-seed determinism regression check, `tools/wilson_ci.py` (done) integrated with `run_reliability_experiments.py`, and literature check note summarizing existing methods and reuse choices.
- **Acceptance criteria:** Every identified failure mode has a documented root cause and deterministic reproducing test, repeat-seed variance is quantified, and benchmark outputs include 95% Wilson CIs.
- **Metrics:** Run-to-run delta across identical seeds (m, rate), per-stage error attribution, 95% Wilson CIs per condition.
- **Tests:** `tests/unit/test_m12_2_reliability_improvements.py` (`4` tests done) + repeat-seed determinism check.
- **Portfolio evidence:** Git tag `m12.1`, regression suite (`65+` tests), `tools/wilson_ci.py`, failure-analysis note, literature note.
- **Depends on:** Nothing (`M12.1`).

---

### `M13` — Precision Fixture Task, Coordinate Frames & Arm Reachability Gate (Status: Planned)
- **Problem:** Coarse bin sorting (`±0.035 m` XY tolerance) hides small hand-eye calibration residuals and depth/pose estimation errors that fail precision assembly.
- **Why it occurs:** Wide `15 cm x 27 cm` sorting bins absorb centimetres of error; lacking an explicit target fixture frame prevents measuring translational (`mm`) and angular (`deg`) clearance sensitivity.
- **Work:** Model a generic machined bracket and target fixture in MuJoCo; formally define `robot_base`, `camera`, `fixture`, `component`, and `reference_marker` frames; command target poses in `fixture` frame; establish geometric success rules (`mm` and `deg`) evaluated against simulator ground truth; sweep fixture clearance as a control parameter; execute an explicit reachability and approach-orientation check on the current 3-DOF + yaw arm with a documented decision gate (upgrade to 6-DOF only if the check fails); lock numeric thresholds and minimum trial counts `N`.
- **Deliverables:** Updated MuJoCo XML scene/task module, frame-definition specification, reachability gate report, and M13 nominal baseline report.
- **Acceptance criteria:** Nominal fixture placement error distributions (`mm` and `deg`) are reported with 95% Wilson intervals across swept clearances, and numeric thresholds/`N` are frozen.
- **Metrics:** Placement translation error (`mm`), angular error (`deg`), clearance-dependent task success rate (`%`) + 95% Wilson CI, arm reachability pass/fail margin.
- **Tests:** Unit tests for frame transforms and geometric verifier thresholds; integration test across nominal fixture clearances.
- **Portfolio evidence:** Nominal placement error distribution plot/table + documented arm-DOF decision gate record.
- **Depends on:** `M12.2`.

---

### `M14` — Simulated Calibration, Drift, Sensor Noise & Error Budget (Status: Planned)
- **Problem:** Without controlled error-source sweeps, it is unknown whether hand-eye calibration residual, camera drift, depth noise, pose estimation, or kinematics dominates fixture failure.
- **Why it occurs:** Operational errors combine non-linearly across frames and clearances and cannot be separated from nominal single-condition runs.
- **Work:** Implement simulated hand-eye calibration using a virtual marker board and measure baseline calibration residual; add switchable, parameterised error injectors for camera extrinsic drift, depth noise, pose-estimation error, and kinematic link/joint offsets; run controlled single-factor and combined error sweeps per `M13` clearance; compute quantitative error-budget attribution.
- **Deliverables:** Calibration residual script/module, parameterised fault/noise suite, success-vs-error curves per clearance, and error-budget attribution table.
- **Acceptance criteria:** Reproducible success-vs-error curves are generated for every swept clearance, and the dominant error source is identified with separated confidence intervals where effects exist.
- **Metrics:** Calibration residual (`mm`, `deg`), fixture placement error (`mm`, `deg`), placement success rate vs. injected error magnitude + 95% Wilson CI, fractional error-budget share.
- **Tests:** Unit tests verifying switchable noise/drift injections are exact; seeded regression benchmark for sweep scripts.
- **Portfolio evidence:** Success-vs-error curves and quantitative error-budget breakdown per clearance.
- **Depends on:** `M13`.

---

### `M14.5` — Camera-Only Physical Shift Validation (Status: Planned)
- **Problem:** Purely simulated camera drift and marker recovery curves provide zero evidence that real camera optics and marker detection behave similarly under real noise.
- **Why it occurs:** Simulated MuJoCo pinhole frames lack real lens distortion, exposure blur, lighting gradients, and mounting tolerances.
- **Work:** Print a ChArUco or AprilTag target board, capture frames from a physical webcam under controlled known camera shifts against a physical reference method of explicitly stated accuracy, compute estimated camera shifts, and compare measured shift accuracy/noise directly against the `M14` simulated drift model.
- **Deliverables:** Camera-only capture/estimation tool under `tools/` or `src/perception/`, physical dataset samples, comparison report stating reference measurement accuracy.
- **Acceptance criteria:** Documented quantitative agreement and disagreement between physical webcam shift measurements and the `M14` simulated drift model, explicitly stating reference accuracy and scoping validation strictly to camera shift measurement (not physical robot execution).
- **Metrics:** Shift estimation error (`mm`, `deg` vs. stated physical reference), spread across repeated captures, divergence from `M14` simulated noise model.
- **Tests:** Unit/offline replay tests running marker shift estimation on recorded test images.
- **Portfolio evidence:** Real webcam-vs-simulation drift comparison table with explicit accuracy bounds.
- **Depends on:** `M14`.

---

### `M15` — Pose-Estimation Comparison: Conventional vs. Learned (Status: Planned)
- **Problem:** Single-heuristic depth median + fixed upright height assumptions (`YOLOLocaliser`) cannot recover full 6D bracket orientation or reliably detect out-of-distribution pose errors.
- **Why it occurs:** 2D segmentation confidence reflects class visibility rather than physical 3D registration residual; height-assumption estimators fail when orientation varies.
- **Work:** Benchmark three estimators on the `M13` bracket task inside the hardware memory budget (checking Apple Silicon GPU/MPS constraints first): (`1`) existing `YOLO` + depth baseline, (`2`) classical CAD point-cloud registration (e.g., ICP/FPFH alignment), and (`3`) one learned pose estimator (hardware permitting). Evaluate whether each estimator's self-reported confidence tracks true pose error against simulator ground truth.
- **Deliverables:** Unified estimator benchmark harness, confidence-vs-error calibration plots, compute latency profile on M4 `16 GB`.
- **Acceptance criteria:** Ground-truth pose error distributions (`mm`, `deg`) and confidence-vs-error correlation reported with 95% Wilson / bootstrap intervals for all evaluated estimators.
- **Metrics:** 3D translation error (`mm`), rotation error (`deg`), rank correlation between reported score and actual error, inference latency (`ms`).
- **Tests:** Estimator interface contract tests and deterministic pose-error metric unit tests.
- **Portfolio evidence:** Comparative benchmark chart (error + latency + confidence calibration) across estimators.
- **Depends on:** `M13`.

---

### `M16` — Deterministic Reference-Marker Monitoring & Decision Logic (Status: Planned)
- **Problem:** Even accurate pose estimators fail silently once camera extrinsics drift between calibration cycles unless an independent monitor checks stationary scene references.
- **Why it occurs:** Target-part detection sees only moving/unknown parts, whereas a fixed `reference_marker` tied to `fixture` separates camera-mount shift from target pose noise.
- **Work:** Build deterministic reference-marker monitor comparing observed marker pose against its expected calibrated relationship (`T_fixture_marker`); calibrate monitor thresholds against `M14`/`M15` distributions; implement strict deterministic state logic choosing `continue`, `reobserve`, `recalibrate` (using exact definition locked in M13/M16), or `stop` cleanly separating stochastic pose noise from extrinsic drift.
- **Deliverables:** Monitor & decision-logic module (`src/`), threshold calibration justification, comparative faulted benchmark (`monitored` vs. `unmonitored`).
- **Acceptance criteria:** Deterministic state machine passes all fault-tree tests and demonstrates measured reduction in false continuations with 95% Wilson CIs on detection metrics.
- **Metrics:** Drift detection precision & recall (`%` + CI), detection latency (trials/observations), false-alarm rate, false-continuation rate, cycle-time cost (`s`).
- **Tests:** Unit tests covering all decision transitions (`continue / reobserve / recalibrate / stop`); integration fault-injection tests for camera drift vs. pose noise.
- **Portfolio evidence:** Confusion/decision-transition audit and precision-recall/false-continuation plots.
- **Depends on:** `M14`, `M15`.

---

### `M17` — Engineering Hardening: Thin ROS 2 Wrapper, C++ Module & CI (Status: Planned)
- **Problem:** Research scripts tied directly to local macOS `.venv_cv` execution lack middleware modularity (`tf2`), compiled parity verification, and automated CI regression checks.
- **Why it occurs:** Initial milestones prioritized rapid Python MuJoCo iteration; `interfaces/`, `launch/`, and `.github/workflows/` remain unimplemented placeholders.
- **Work:** Build a thin ROS 2 wrapper exposing `tf2` coordinate frames and a calibration/monitor node using `interfaces/`; implement one performance- or kinematics-critical C++ module matched numerically to its Python reference; set up automated CI workflows running unit and regression checks.
- **Deliverables:** ROS 2 package/launch integration (`interfaces/`, `launch/`), C++ module with Python bindings/test harness, active `.github/workflows/` CI config.
- **Acceptance criteria:** Automated tests pass cleanly in CI and C++ outputs match the Python reference across test vectors within a documented numerical tolerance.
- **Metrics:** C++ vs. Python numerical discrepancy (`abs` / `rel` error), CI pass rate, execution runtime comparison.
- **Tests:** Cross-language parity tests (C++ vs. Python), ROS 2 node/TF launch smoke tests, full regression suite in CI.
- **Portfolio evidence:** Green CI workflow badge/log, TF tree visualization, C++-vs-Python parity test report.
- **Depends on:** `M16`.

---

### `M18` — Final Benchmark, Engineering Report & Demo Video (Status: Planned)
- **Problem:** Multi-milestone work across simulation, error budgets, physical shift checks, and ROS 2/C++ needs one unified reproducible entry point and rigorous limitations synthesis.
- **Why it occurs:** Individual milestone scripts accumulate fragmented parameters unless frozen behind a single one-command benchmark and coherent technical report.
- **Work:** Implement one reproducible single-command benchmark orchestrating the final `continue / reobserve / recalibrate / stop` evaluation; author a focused 4–6 page technical report; record a synchronized simulation + physical shift demo video; document explicit simulation/hardware limitations.
- **Deliverables:** Single-command benchmark CLI, 4–6 page engineering report (`docs/`), demo video artifact, transparent limitations section.
- **Acceptance criteria:** Clean single-command execution reproduces published tables/plots with 95% Wilson CIs, report matches verified artifacts cleanly, and all claims audit cleanly against repository evidence.
- **Metrics:** End-to-end positioning success rate (`%` + 95% CI), false-continuation rate, cycle time (`s`), parity with `M13–M17` error budgets.
- **Tests:** End-to-end smoke check verifying report generation without errors.
- **Portfolio evidence:** 4–6 page report, single-command benchmark output bundle, demo video.
- **Depends on:** `M17`.

---

## Part C. Deferred Backlog (Not Scheduled)

- Advisory VLM verifier experiment (never makes execution decisions; post-M18 only).
- Shelf-slot placement geometry task.
- Further low-friction gripper/slip recovery beyond current `6/10` physics boundaries.
- Low-cost physical arm validation extensions.
- Broad domain randomisation extensions for synthetic textures/lighting.

---

## Part D. Cross-Cutting Engineering Rules

1. **Seeds:** Every randomised test or sweep fixes explicit integer seeds and records full environment metadata.
2. **Intervals:** Every binomial success/recovery/detection rate reports exact `k / N` alongside `95%` Wilson score confidence intervals (`tools/wilson_ci.py`). No difference is claimed unless intervals separate or paired statistical justification is shown.
3. **Regression tests:** Every diagnosed failure receives a dedicated reproducing regression test before closing the fix.
4. **Sim vs. Physical labelling:** Every table, chart, and summary labels simulation measurements (`MuJoCo simulation only`) separately from physical checks (`M14.5` camera shift only; no physical arm execution claimed).
5. **Definition of Done (any milestone):** Code modularized -> Problem/metrics documented -> Automated tests + regressions passing -> Artifacts saved in `benchmarks/` with CIs -> Docs + Claims Audit verified with zero unsupported claims.

---

## Part E. Indicative Timeline *(Part-Time Estimates, Not Commitments)*

| Milestone | Focus | Indicative Estimate (Part-Time) | Status |
|---|---|---|---|
| `M1–M12.1` | Core cell, perception, inspection, verification, fault recovery, 10-seed eval | Prior baseline | Implemented (`m12.1` at `21b256a`) |
| `M12.2` | Root-cause fixes, determinism check, Wilson CIs, failure note, literature check | Weeks 1–3 | **Partial** (`c57b89f` + `tools/wilson_ci.py`) |
| `M13` | Precision fixture task, frames, ground truth, thresholds, reachability gate | Weeks 4–6 | Planned |
| `M14` | Calibration, drift, sensor noise & error-budget sweeps | Weeks 7–12 | Planned |
| `M14.5` | Physical webcam + printed marker-board shift validation | Weeks 11–13 | Planned |
| `M15` | Pose-estimation comparison (YOLO+depth vs. CAD vs. learned) | Weeks 13–18 | Planned |
| `M16` | Deterministic reference-marker monitor & decision logic | Weeks 19–23 | Planned |
| `M17` | Thin ROS 2 wrapper (`tf2`), matched C++ module, CI | Weeks 24–30 | Planned |
| `M18` | One-command final benchmark, 4–6 page report & demo video | Weeks 31–36 | Planned |
| `Deferred` | Advisory VLM verifier, shelf slot, low-friction slip, physical arm extensions | Post-M18 | Deferred backlog |
