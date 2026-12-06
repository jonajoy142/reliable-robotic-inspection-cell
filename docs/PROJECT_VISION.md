# Project Vision — Calibration-Aware Vision-Guided Precision Positioning

**Current Baseline:** `M12.2` Complete (built on `m12.1` tag `21b256a` and `c57b89f`, simulation only)  
**Constraint:** All behaviour described here targets MuJoCo simulation until physical validation deliverables in M14.5 or hardware-permitting extensions explicitly state otherwise.

---

## 1. Problem

A vision-guided robot cell can segment and detect a target part accurately in camera pixels yet still place it outside physical tolerance because small systematic and stochastic errors compound along the estimation-to-control chain:

$$\text{Camera Pose / Mounting Drift} \to \text{Hand-Eye Calibration Residual} \to \text{Depth Measurement Noise} \to \text{Pose Estimation Error} \to \text{Robot Kinematics / Tracking Error}$$

In simulation, under ideal optics and zero camera drift, a fixed pick-and-place cell can mask these sensitivities behind coarse bin openings. Tighter geometric tolerances expose when localisation offsets or slow extrinsic shifts cause silent placement failures.

---

## 2. Reference Use Case

The planned precision task replaces coarse multi-bin sorting as the primary benchmark with a **generic machined bracket picked and positioned onto a fixture with a defined clearance**.

- This setup serves purely as a **generic engineering testbed** for studying error budgets, tolerance curves, and calibration monitoring.
- It is **not** a reproduction, digital twin, or validation of any Airbus process or certified aerospace assembly workflow.

---

## 3. Engineering Question

> *How much hand-eye calibration residual, camera drift, depth noise, and pose-estimation error can the cell tolerate at a given fixture clearance; which error source dominates the error budget; and can a reference-marker monitor detect degradation early enough to cleanly choose between **continue**, **reobserve**, **recalibrate**, or **stop**?*

---

## 4. Coordinate Frames to Define in M13

To replace implicit world-frame heuristics (`table_surface_z_m + half_height_m`), M13 will define explicit rigid transforms across five named frames:

1. **`robot_base`** — fixed manipulator base frame (`robot_base` in MuJoCo).
2. **`camera`** — overhead optical frame (`overhead_rgbd_camera`, OpenCV axes).
3. **`fixture`** — target assembly fixture frame against which clearance and placement error are measured.
4. **`component`** — rigid frame attached to the generic machined bracket.
5. **`reference_marker`** — fiducial marker having a known, stable physical relationship (`T_fixture_marker` / `T_base_marker`) to the fixture so camera or mounting drift becomes observable without touching ground-truth simulator poses.

---

## 5. Semantics of Recovery & Monitoring Responses

Deterministic recovery decisions (no learned or LLM execution control) will separate four distinct operational actions:

| Decision | Trigger Condition (Conceptual) | Operational Meaning & Limitation |
|---|---|---|
| **`continue`** | Marker residual and pose confidence remain inside calibrated bounds | Proceed with nominal fixture placement. |
| **`reobserve`** | Transient stochastic pose noise or dropped/missed view without marker shift | Re-acquire RGB-D observation from `observe` pose. Helps noisy pose estimates, **does not** fix a physically shifted camera. |
| **`recalibrate`** | Reference-marker residual exceeds drift threshold while fixture relationship remains known | Must be explicitly defined in M13/M16 as **either** re-estimating the active camera-to-base transform from known reference markers **or** raising an operator recalibration flag and pausing automated placement (decision locked in M13/M16 and documented). |
| **`stop`** | Unrecoverable error, exceeded retry budget, collision/IK rejection, or ambiguous recalibration state | Safe halt (`FAILED_SAFE_STOP`) logging structured failure evidence without claiming success. |

---

## 6. Scope: In, Out, and Deferred

- **In Scope:** MuJoCo precision fixture task (`M13`); simulated calibration, drift, depth-noise models, and error-budget sweeps (`M14`); camera-only webcam + printed ChArUco/AprilTag shift validation (`M14.5`); conventional vs. learned pose-estimation comparison (`M15`); deterministic reference-marker monitoring (`M16`); thin ROS 2 wrapper, matched C++ module, CI, and final benchmark (`M17–M18`).
- **Out of Scope:** Custom or new calibration algorithms; certified aerospace-grade accuracy; aircraft assembly validation; autonomous physical-hardware fault recovery; LLM/agentic execution controllers.
- **Deferred (Post-M18 Backlog):** Optional VLM verifier experiment (advisory only, never issues control decisions); shelf-slot placement target; further low-friction slip research beyond `6/10` physics bounds; low-cost physical arm validation extensions.

---

## 7. How Existing Work Carries Forward

Every subsystem built during `M1–M12.2` is retained with a focused role in the precision-positioning pipeline:

| Existing Part (`M1–M12.2`) | Evidence Path | Next-Level Role (`M13–M18`) |
|---|---|---|
| MuJoCo cell & 3-DOF + yaw arm | `simulation/models/inspection_cell.xml`, `src/manipulation/kinematics.py` | Simulation testbed; arm retained until an explicit `M13` reachability/orientation gate evaluates fixture insertion requirements |
| Overhead RGB-D, YOLO & 3D back-projection | `src/perception/camera.py`, `yolo_localisation.py` | Baseline pose estimator against which classical CAD registration and one learned estimator are compared in `M15` |
| Fault injection (`FaultInjector`, `PerceptionFaultType`) | `src/manipulation/fault_injection.py`, `src/recovery/faults.py` | Extended from missed picks and bin false positives to hand-eye calibration offsets, camera drift, and depth sensor noise (`M14`) |
| Independent verifiers (`GraspVerifier`, `PlacementVerifier`) | `src/manipulation/verification.py` | Evolved into ground-truth geometric placement verification in the `fixture` frame (`mm` and `deg`, `M13`) |
| Bounded recovery & safe-stop policy | `src/recovery/policy.py`, `src/application/inspection_cell.py` | Forms the deterministic semantics of the `continue / reobserve / recalibrate / stop` decision layer (`M16`) |
| Benchmark runner, metrics & `67` tests | `experiments/run_reliability_experiments.py`, `tools/wilson_ci.py`, `tests/` | Gains confidence intervals (`tools/wilson_ci.py`), error-budget outputs (`M14`), and serves as the regression suite |
| `CrackCNN` defect classifier & bin sorting | `src/perception/crack_inspector.py`, `src/verification/policy.py` | Retained as secondary capability with synthetic-data limitations explicitly documented |

---

## 8. Existing Practice & Prior Work

> *"No novelty is claimed. The contribution is a careful, reproducible measurement of an established practice."*

The following prior-work references were checked in [`docs/M12_2_LITERATURE_NOTE.md`](M12_2_LITERATURE_NOTE.md) to identify established calibration-verification, hand-eye drift monitoring, and sim-to-real practices reused in `M13–M18`:

1. **Basler End-to-End Accuracy Test** (`docs.baslerweb.com`, `rc_visard`/`rc_cube`, `rc_april_tag_detect`) — AprilTag check sheet validating image-to-TCP end-to-end error for recalibration decisions.
2. **Zivid Hand-Eye Verification & Re-Calibration Maintenance Guide** (`support.zivid.com`, `ZVDA-CB01`) — Separates infield camera trueness checks from Touch Test, Residual, Re-projection, and Stitching verification.
3. **Universal Robots ActiNav** — CAD-matched 6D orientation and autonomous collision-free machine tending beyond coarse pick-and-drop.
4. **Enebuse (2024)** — *A Novel Self-Recoverable Hand-Eye Calibration Technique for Vision-Guided Robot*, PhD Thesis, Coventry University (May 2024).
5. **Enebuse et al. (2022)** — *Accuracy evaluation of hand-eye calibration techniques for vision-guided robots*, *PLOS ONE* `17(10): e0273261`, `doi:10.1371/journal.pone.0273261`.
6. **Aljalbout et al. (2026)** — *The Reality Gap in Robotics: Challenges, Solutions, and Best Practices*, `arXiv:2510.20808` (*Annual Review of Control, Robotics, and Autonomous Systems*, 2026).

---

## 9. Success Criteria

Final numeric thresholds are **to be set in M13** once bracket geometry and reachability bounds are measured. The evaluation structure below is **PROPOSED**:

- **PROPOSED:** Parametric clearance sweep across controlled fixture tolerances (for example `0.5 mm`, `1.0 mm`, `2.0 mm`, `5.0 mm`).
- **PROPOSED:** Geometric success criteria expressed explicitly as translational error (mm) and angular error (degrees) in the `fixture` frame against MuJoCo ground truth.
- **PROPOSED:** Minimum trial count `N` fixed per experimental condition before comparing methods.
- **PROPOSED:** Report `95%` Wilson confidence intervals (`tools/wilson_ci.py`) on every proportion.
- **PROPOSED:** Claim no performance difference between compared configurations unless their `95%` Wilson confidence intervals separate (or pre-registered paired uncertainty analysis justifies it).

---

## 10. Risks and Mitigations

| Risk | Potential Impact | Mitigation |
|---|---|---|
| Simulated drift barely affects placement success | Error-budget curves flatten and fail to stress monitoring | Verify bracket clearance range first in `M13`; refine fixture clearance or test question cleanly rather than forcing artificial faults. |
| Runtime nondeterminism (`YOLO` / Apple `mps`) | Baseline changed `46/60 -> 48/60` (`m12.1` vs `c57b89f`) | `M12.2` (`tools/check_determinism.py`) traced that shift to vertical-retreat code and verified `0.000000 m` repeat variance; keep fixing seeds and re-checking when new GPU estimators arrive in `M15`. |
| Simulation-to-reality mismatch | Synthetic depth/contact curves diverge from physical cameras/arms | Separate simulation evidence strictly; validate camera-shift measurement independently via `M14.5` physical marker-board test. |
| Scope creep (VLM agents / premature hardware builds) | Delays calibration, error budget, and monitoring core | Keep VLM/shelf/slip/low-cost arm in deferred backlog until `M18` completes. |

---

## 11. Engineering Principles

1. **Evidence traceability:** Every claim, figure, and capability status maps to a file, test, or saved result (`TODO: confirm` if missing).
2. **Explicit maturity labels:** Classify capabilities honestly as `Implemented`, `Partial`, `Planned`, or `Out of scope`.
3. **Immutable history:** Never rewrite historical milestone tags or overwrite prior baseline records without preserving comparison provenance (`m12.1` at `21b256a`).
4. **Factual simulation wording:** State conditions explicitly (*"in MuJoCo simulation, under these noise/fault models"*); avoid unsubstantiated superlatives.
5. **Strict sim/physical separation:** Keep simulated curves cleanly separated from `M14.5` camera-only measurements.
6. **Deterministic execution control:** No LLM or VLM makes execution decisions; monitoring and recovery run strictly through deterministic state logic.
7. **Problem-first milestone specs:** Define the problem, cause, evaluation method, and measurable acceptance criteria before writing code.
