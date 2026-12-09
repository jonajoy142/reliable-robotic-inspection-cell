# M14 Phase C Report — Grasp Stability, SE(2) Bracket Refinement, Release Clearance

**Scope:** MuJoCo simulation only. `6-DOF` arm with `use_grasp_stability=True`; `3-DOF` preserved unchanged. `40` trials (`2` arms × `2` yaw conditions × `10` seeds `[7..97]`).

## Changes
- `BracketLocaliser._refine_bracket_pose_se2`: Gauss-Newton subpixel `(x, y, yaw)` fit (soft-box indicator + datum dot), enabled via `refine_bracket_se2`.
- `FixtureTaskCell._move_to_pose(max_joint_speed_rad_s=...)`: duration stretched so cosine-blend peak joint speed `<= 0.65 rad/s`.
- Release clearance `0.5 mm` (was config `place_clearance_m`); close `0.35 s` (was `0.25 s`); lift `0.75 s` (was `0.45 s`).
- Fix: `FixtureErrorBudgetInstrumentor` move wrapper now forwards `max_joint_speed_rad_s`; Phase C runner imports `wilson_ci` from `tools.wilson_ci`.

## Before (Phase B) vs. After (Phase C), `6-DOF`

| Condition | Stage | Final XY mean (max) | Final yaw mean | Pass `5/2/1/0.5 mm` |
|---|---|---:|---:|---|
| aligned | Phase B | `0.605` (`0.793`) mm | `0.281°` | `10/10`, `10/10`, `10/10`, `2/10` |
| aligned | **Phase C** | **`0.106` (`0.214`) mm** | **`0.074°`** | `10/10`, `10/10`, `10/10`, **`10/10`** `[72.25, 100.0]` |
| randomised | Phase B | `0.869` (`3.002`) mm | `0.503°` | `10/10`, `8/10`, `7/10`, `6/10` |
| **randomised** | **Phase C** | **`0.350` (`0.802`) mm** | **`0.076°`** | `10/10`, **`10/10`**, **`10/10`** `[72.25, 100.0]`, **`8/10`** `[49.02, 94.33]` |

Phase C error stages (mean mm): in-hand slip `0.251` / `0.187`, pick+grasp `0.079` / `0.067`, release settle `0.029` / `0.074` (aligned / randomised).

`3-DOF` (preserved): aligned `2.973` mm, `0/10` at `1.0 mm`; randomised `5.594` mm, `59.7°` yaw, `0/10`.

## Notes
- Speed cap kept at `0.65 rad/s`: slip stayed `<= 0.25 mm` mean, within tolerance, so the `0.45 rad/s` fallback was not needed.
- `0.5 mm` randomised `8/10` has a wide CI (`[49.02, 94.33]`); it is not distinguishable from Phase B's `6/10` `[31.27, 83.18]` by CI separation. The `1.0 mm` randomised gain (`7/10` → `10/10`) likewise has overlapping CIs; the aligned `0.5 mm` gain (`2/10` `[5.67, 50.98]` → `10/10` `[72.25, 100.0]`) separates.
- Evidence: `benchmarks/m14_phase_c_{results.json,summary.csv,comparison.png}`; Phase B figures from `docs/M14_PHASE_B_REPORT.md`. `N = 10` per condition; simulation only.
