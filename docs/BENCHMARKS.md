# Benchmarks

MuJoCo simulation only; nothing here is a physical-hardware result. Every number traces to a saved artifact in `benchmarks/` or to a deterministic test.

## 1. Methodology

* **Seeds / N:** fixture benchmarks use 10 fixed seeds `[7, 17, …, 97]` per condition (`N = 10`); the M12 sorting benchmark uses 10 seeds × 7 scenarios.
* **Proportions:** reported as exact `k/N` with 95 % Wilson score intervals from [`tools/wilson_ci.py`](../tools/wilson_ci.py). A difference is claimed only when intervals separate; otherwise it is called out as not distinguishable.
* **Determinism:** `tools/check_determinism.py` verifies repeat-seed runs; M20–M22 results use fixed seeds / no randomness, so single runs are reproducible (but have no CI).
* **Ground truth:** placement error is measured by `FixturePlacementVerifier` in the fixture frame (mm, deg), never from estimator output.

## 2. Error-budget waterfall (6-DOF fixture placement)

| Stage | Error source | Before → after | Artifact |
|---|---|---|---|
| Perception | fixture target XY (marker → fixture chain; yaw 0.778° → 0.005°) | **1.661 → 0.088 mm** | `m14_phase_a_results.json` |
| Control | place-controller XY (randomised yaw, mean) | **0.992 → 0.045 mm** | `m14_phase_b_results.json` |
| End-to-end | final placement XY (randomised yaw, mean; Phase B → C) | **0.869 → 0.350 mm** (max 3.002 → 0.802) | `m14_phase_c_results.json` |

![M13 baseline error budget](../benchmarks/m14_baseline_error_budget.png)
*Baseline (M13): decomposed XY error budget, stage growth, and place-descend joint error.*

![M14 precision progression](../benchmarks/m14_phase_c_comparison.png)
*Baseline → Phase A → B → C progression, randomised-yaw attribution, and pass rates (Phase C panel C legend overlaps some bars; exact counts are in the table below).*

Phase C error stages (mean mm, aligned / randomised): in-hand slip 0.251 / 0.187, pick+grasp 0.079 / 0.067, release settle 0.029 / 0.074.

Placement pass rate vs. clearance, 6-DOF (`k/N`, Wilson 95 %):

| Condition | 5.0 mm | 2.0 mm | 1.0 mm | 0.5 mm |
|---|---|---|---|---|
| aligned, M13 baseline | 10/10 | 1/10 | 0/10 | 0/10 |
| aligned, after Phase C | 10/10 | 10/10 | 10/10 | **10/10** [72.25, 100] |
| randomised, M13 baseline | 10/10 | 3/10 | 0/10 | 0/10 |
| randomised, after Phase C | 10/10 | 10/10 | **10/10** [72.25, 100] | 8/10 [49.02, 94.33] |

Honest reading: the aligned 0.5 mm gain (2/10 [5.67, 50.98] → 10/10) separates; the randomised 0.5 mm result (8/10 vs Phase B 6/10 [31.27, 83.18]) and the randomised 1.0 mm step overlap and are *not* claimed as significant. The 3-DOF arm is preserved as a baseline and fails the tight gates (aligned 2.973 mm; randomised 5.594 mm with 59.7° yaw error).

## 3. Covariance-aware fusion (M20)

0.7 mm injected sensor noise, 20 seeds (`benchmarks/m20_covariance_results.json`; `experiments/run_m20_covariance_benchmark.py`):

| Observations fused | Position RMS error | Mean declared σ |
|---|---|---|
| 1 | 1.138 mm | 0.716 mm |
| 4 | **0.692 mm** | **0.358 mm** |

Declared σ halves as predicted by `σ/√n`; measured RMS error falls ×0.61 (the closed-form fit covariance is optimistic and errors include systematic components).

## 4. Compliant vs. stiff insertion (M21)

Lateral fixture-localisation error along Y (pocket clearance ±5 mm); success = BT `SUCCESS` including the 5 mm verification gate. One deterministic run per cell (`benchmarks/m21_insertion_results.json`, `experiments/run_m21_insertion_benchmark.py`).

| Y error | stiff: outcome · peak F · lateral | compliant: outcome · peak F · lateral |
|---|---|---|
| 0 mm | SUCCESS · 0.0 · 0.0 N | SUCCESS · 0.0 · 0.0 N |
| 4 mm | SUCCESS · 0.0 · 0.0 N | SUCCESS · 0.0 · 0.0 N |
| 7 mm | SUCCESS · **12.0** · 5.4 N | SUCCESS · **6.1** · 2.8 N |
| 8 mm | SAFE_STOP (outside gate) · 12.2 · 7.2 N | SUCCESS · 6.6 · 3.6 N |
| 10 mm | SAFE_STOP (jam) · 18.2 · 7.7 N | SAFE_STOP (force abort at 12 N) · 12.0 · 1.2 N |
| 12 mm | SAFE_STOP (jam) · 23.0 · 7.7 N | SAFE_STOP (search exhausted) · 3.0 · 2.2 N |

Compliance halves peak contact force in the capture range (12.0 → 6.1 N at 7 mm), recovers the 8 mm case, and aborts at ≤ 12 N instead of grinding into the rails. Nominal (0–4 mm) behaviour is unchanged. Single runs: no confidence intervals are claimed, and the capture boundary is contact-dynamics sensitive.

**Caveat: success from about 6 to 7.5 mm is not robust.** The table above is from macOS. A finer sweep, one run per cell, on macOS and in the Linux Docker image (peak force in N; "jam" = `FAILED_SAFE_STOP` after the search was exhausted):

| Y error | macOS stiff | macOS compliant | Linux stiff | Linux compliant |
|---|---|---|---|---|
| 6.0 mm | 6.2 | 3.7 | 8.3 | 3.8 |
| 6.5 mm | 9.2 | 3.7, **jam** | 11.0 | 3.9, **jam** |
| 6.8 mm | 11.8 | 5.2, **jam** | 12.3 | 3.5, **jam** |
| 6.9 mm | 10.8 | 5.8 | 12.3 | 3.6, **jam** |
| 7.0 mm | 12.0 | 6.1 | 13.5 | 3.0, **jam** |
| 7.1 mm | 12.3 | 3.6, **jam** | 13.5 | 6.5 |
| 7.2 mm | 11.0 | 3.6, **jam** | 13.6 | 6.5 |
| 7.5 mm | 12.1 | 3.1, **jam** | 14.6 | 2.9, **jam** |
| 8.0 mm | 12.2, outside gate | 6.6 | 15.4, outside gate | 6.5 |

Compliance lowered peak force in every one of these runs, but from 6.5 to 7.5 mm it often jams where the stiff descent seats. Exactly 6.0 mm seats on both platforms, but a macOS trial at Y 5.76 mm with X −0.23 mm also jammed. The 7 mm row therefore supports a force claim, not a success claim. `experiments/run_m21_insertion_robustness.py` measures success rates with Wilson CIs over jittered offsets; its results are not included yet.

## 5. Fault-injection matrix (M22)

Headless runs of `experiments/run_m22_live_demo.py`; faults injected tick-synchronously at tick 0; asserted by `tests/integration/test_m22_demo_scenarios.py`. One deterministic run each.

| Scenario | Injected fault | Path through the tree | Outcome |
|---|---|---|---|
| nominal | – | Perceive → Grasp → Transit → Place → Verify | SUCCESS |
| noise | 0.7 mm sensor noise | gate rejects σ 0.51 > 0.50 → reobserve (fusion) → place | SUCCESS |
| occlude | next 2 localisations blank | Localise fails ×2 → reobserve | SUCCESS |
| drift | 3 mm marker offset | residual 2.9 mm → recalibrate once → still drifted | FAILED_SAFE_STOP |
| slip | 4 mm in-hand shift | `Slip` → put back → re-perceive → re-grasp → re-place (`place_retries = 1`) | SUCCESS |
| jam | 7 mm lateral error + 3 N limit | `Jam: contact force 3.0 N` → retract → stop, no Verify | FAILED_SAFE_STOP |

## 6. Task 1 sorting baseline (M12, 140 trials)

`proposed` vs `baseline` recovery on the earlier sorting cell, e.g. `false_positive_bin` 48/60 → 60/60 [93.98, 100], `missed_detection` 49/60 → 60/60, `localisation_offset` 0/10 → 10/10 [72.25, 100], `low_friction_slip` 0/10 → 6/10 [31.27, 83.18] (remaining failures documented as physics limits), `persistent_missed_grasp` 0/10 both. Source: `benchmarks/reliability_results.json`, `reliability_summary.csv`.

## 7. Reproduce

```bash
python3 -m unittest discover                                   # 189 tests
python3 tools/wilson_ci.py                                     # CIs from saved M12 results
python3 experiments/run_m20_covariance_benchmark.py            # §3
python3 experiments/run_m21_insertion_benchmark.py             # §4
python3 experiments/run_m21_insertion_robustness.py            # §4 caveat, success rates (slow)
python3 experiments/run_m22_live_demo.py --headless --scenario slip --hud   # §5
```
