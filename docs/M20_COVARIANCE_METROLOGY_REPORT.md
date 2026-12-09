# M20 — Covariance-Aware Metrology (report)

## 1. Mathematical formulation & design rationale

**Why.** M19's Gate compared `sigma_mm` against a budget, but no estimator produced σ. M20 derives it from the Gauss-Newton fit that already localises the bracket and marker, then fuses repeated observations so *reobserve* demonstrably shrinks uncertainty.

**Gauss-Newton SE(2) fit** (`BracketLocaliser._gauss_newton`). State `θ = [x, y, ψ]`, stacked pixel residual `r(θ) ∈ R^m`, minimised by damped GN, bounded to ±15 mm / ±15°.

**Pose covariance** (`BracketLocaliser._se2_covariance`), evaluated at the converged `θ̂` with a finite-difference Jacobian `J = ∂r/∂θ` (steps `[1e-5, 1e-5, 1e-4]`), *undamped*:

```
sigma_r^2 = (r^T r) / (m - 3)
Sigma     = sigma_r^2 * (J^T J)^-1          (3x3 over [x_m, y_m, yaw_rad]; symmetrised)
```

`residual_rms = sqrt(r^T r / m)`. Planar σ reported to the Gate: `sigma_xy_mm = 1000 * sqrt(λ_max(Sigma[:2,:2]))` (worst axis, 1σ). Caveat: adjacent pixels are correlated, so the closed form is optimistic; it is a *relative* uncertainty that responds to texture/occlusion, and injected sensor noise is declared separately below. A rejected fit (outside bounds) or missing ROI yields `accepted=False`, `Sigma = ∞`.

**Marker residual** (`CellOps._marker_residual_mm`): planar distance between measured marker XY and the calibrated reference `T_world_fixture · T_fixture_marker`, in mm. (The fit's own `sigma_r` / `residual_rms` are also exposed on `Se2Fit`.)

**Sensor-noise model.** With injected Gaussian noise `(σ_n, σ_ψ)` added to each bracket measurement `z_k`, the measurement covariance is
`R_k = Sigma_fit,k + diag(σ_n², σ_n², σ_ψ²)`.

**Fixed-lag information filter** (`perception/pose_filter.py`). The fixture/bracket is static (process noise `Q = 0`), so the EKF reduces to an information sum over the last `L` measurements (`L = 8`):

```
Lambda = Σ_k R_k^-1                              P = Lambda^-1
x̂      = x_ref + P Σ_k R_k^-1 · wrap(z_k − x_ref)    (x_ref = latest z, yaw residual wrapped to [−π, π])
```

Equivalent recursive EKF update (verified equal in `test_matches_recursive_kalman_update`):

```
K  = P⁻ (P⁻ + R)^-1
x⁺ = x⁻ + K · wrap(z − x⁻)
P⁺ = (I − K) P⁻
```

For `n` equal independent measurements `σ⁺ = σ/√n`: four observations halve σ. Measurement noise is assumed independent between re-observations (true for the injected noise; real render noise is only partly independent).

**Gate policy (unchanged tree, new inputs).** `Gate` fails with `noisy` when `sigma_mm > max_sigma_mm` and `drift` when `marker_residual_mm > drift_threshold_mm`. `CellOps.tree_config()` sets `max_sigma_mm` = placement clearance budget (0.5 mm for the 6-DOF grasp-stability profile).

## 2. File-by-file architecture & data flow

```
perception/bracket_localisation.py  Se2Fit(xy, yaw, cov, sigma_r, residual_rms, n, accepted);
                                    _refine_{bracket,marker}_pose_se2 → Se2Fit;
                                    Bracket/MarkerPoseEstimate.fit (optional, default None)
perception/pose_filter.py           FixedLagInformationFilter(update/estimate/reset, sigma_xy_mm)
task_execution/fixture_tree.py      Observation.n_obs (new, default 1)
task_execution/cell_ops.py          localise(): fit → +sensor noise → R_k → filter → fused pose
                                    (grasp uses fused pose); marker residual; tree_config();
                                    recalibrate(); release_and_retreat() resets filter
tests/unit/test_m20_covariance.py   closed-form Σ, PSD, 1/√n, Kalman equivalence, wrap, lag, tree gating
tests/integration/test_m19_tree_on_cell.py  live sigma, shrinkage, noisy→reobserve→place,
                                    extreme-noise safe-stop, persistent-drift safe-stop
experiments/run_m20_covariance_benchmark.py  manual 1-obs vs 4-obs benchmark → benchmarks/m20_covariance_results.json
```

Data flow per Perceive tick: `capture_rgbd → estimate_bracket_pose (fit.Σ) + estimate_marker_pose → [+noise] → filter.update(z, Σ+R_sensor) → (x̂, P) → Observation(sigma_mm, marker_residual_mm, n_obs) → Gate`. Fused `x̂` replaces the bracket pose used for grasping.

## 3. Recovery / failure edge cases

| Case | Behaviour |
|---|---|
| σ > budget on first look | `noisy` → ReobserveSubtree (≤ 3 retries = 4 localisations); σ shrinks ~1/√n; passes as soon as fused σ ≤ budget |
| Extreme noise (e.g. 10 mm) | 4 localisations still > budget → `FAILED_SAFE_STOP`, no grasp attempted, `reobserve_attempts == 3` |
| Marker drift > 1 mm | `drift` → one `recalibrate()` (clears filter history; **reference not moved**) → persistent drift fails the second gate → safe-stop; transient drift clears |
| Fit rejected / no ROI | `Sigma = ∞`; without injected noise `sigma_mm=None` (gate skips); with noise model the sensor covariance alone is used |
| Non-finite covariance | filter raises; `CellOps` never feeds it |
| Regrasp / bracket moved | `release_and_retreat()` resets the filter so stale poses are not fused |
| Yaw near ±π | residuals wrapped; fused yaw stays near ±π (tested) |
| Not modelled | injected noise shifts the pose estimate only; marker drift injection affects the residual, not placement |

## 4. Benchmark before / after

| Metric | Before (M19) | After (M20) |
|---|---|---|
| σ source | none (`sigma_mm=None`) | live `sqrt(λmax(Σ_xy))` from GN fit |
| Nominal σ / marker residual (6-DOF cell) | n/a | 0.15 mm / 0.09 mm (< 0.5 / 1.0 mm gates) |
| Fused σ, 4 obs vs 1 obs | no fusion | ×0.50 (exact 1/√n; `test_repeated_observation_shrinks_sigma`) |
| Noise 0.7 mm, budget 0.5 mm | would grasp on one noisy look | gate rejects, reobserves, fuses (σ≈0.72→0.51→0.41 at n=1,2,3), places |
| Noise 10 mm | grasps on bad pose | safe-stop, no grasp |
| Position RMS error 1 vs 4 obs | — | run `python3 experiments/run_m20_covariance_benchmark.py` (not executed in-agent per the no-multi-seed rule); expected ≈ ×0.5 |
