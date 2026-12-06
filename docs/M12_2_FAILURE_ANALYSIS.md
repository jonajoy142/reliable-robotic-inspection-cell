# M12.2 Failure Analysis, Determinism Audit & Uncertainty Intervals

**Scope:** MuJoCo simulation (`HEAD c57b89f` vs. tag `m12.1` at `21b256a`, `10` seeds `[7, 17, 27, 37, 47, 57, 67, 77, 87, 97]`, `140` trials).

---

## 1. Determinism Check & `46/60 -> 48/60` Baseline Root Cause

Running [`tools/check_determinism.py`](../tools/check_determinism.py) twice back-to-back on identical seeds (`7, 47, 57`) established **exact repeatability** across the full stack on Apple Silicon M4 (`MuJoCo` + `RGBDCamera` + `YOLO11n-seg mps` + `CrackCNN mps`):
- `max_qpos_diff = 0.0e+00`, `max_rgb_diff = 0`, `max_depth_diff = 0.0e+00 m`, `max_mask_xor = 0 px`, `max_xyz_diff = 0.000000 m`, `max_cnn_diff = 0.000000`, and `same_statuses = True` across full closed-loop repeats (`nominal_randomised` `seeds 7, 57`; `false_positive_bin` `seeds 7, 47`).
- **Root cause of `false_positive_bin` `baseline` `46/60 -> 48/60`:** Comparing `21b256a` vs. `c57b89f` JSON records confirms `raw_07_small_block` (`seed=7`) and `raw_07_cylinder` (`seed=47`) received **identical** detected coordinates (`[0.6727, -0.1833, 0.368]` and `[0.6742, 0.0301, 0.380]`). The preceding `raw_05`/`raw_06` baseline picks failed tracking (`0.0368 rad` / `0.0096 rad`) during `PLACE_DESCEND` over `pass_bin`. In `c57b89f`, `PickAndPlaceExecutor` added an unconditional vertical retreat to `transport_xyz` after `PLACE_DESCEND` failure ([`src/manipulation/pick_and_place.py`](../src/manipulation/pick_and_place.py)), clearing `pass_bin` before exit so the following `raw_07` move no longer grazed `pass_bin_right` (`-0.0001 m` / `-0.0007 m`).

---

## 2. Per-Mode Failure Classification & Resolution

| Issue & Affected Cases | Stage & Per-Stage Evidence | Category | Resolution (`c57b89f`) & Residual Risk |
|---|---|---|---|
| **Nominal & `uncertain_bin` overhang (`seed=57`, `M12.1`: `3` scenarios at `59/60`)** | `part_small_block` scored `UNCERTAIN` (`p_crack=0.4713`) $\to$ slot `(0.630, 0.365) m`, `place_z=0.3840 m` (`reach=0.816 m`). Grasp succeeded (`width=0.0352 m`, `lift_gain=0.1148 m`), then `PLACE_DESCEND` collided: `forearm_link<->uncertain_bin_left (-0.0033 m)`, `defect_bin_right (-0.0006 m)`. | **Collision** *(geometry)* + Recovery drop hazard | Added joint-space planning margin (`6.0 mm`) via `mj_geomDistance` and inner same-bin slot fallback `(0.630, 0.245)` in `proposed` mode (`60/60` across all 3 scenarios); added table-safe release if `PLACE_DESCEND` aborts while holding (`Baseline` stays at `59/60`). |
| **`low_friction_slip` (`seed=37`)** | Attempt 0 (`mu=0.020`) passed initial lift, then dropped during `TRANSPORT_VERIFICATION` onto open table `(0.4665, 0.1072, 0.375) m`. Retry opened fixed `0.080 m` jaws and clipped `defect_bin_front` by `-0.0052 m` (`DESCEND_TO_GRASP`). | **Slip $\to$ Collision** *(jaw width)* | Added `adaptive_approach_width` (`proposed`) narrowing jaws only near walls (`<= 0.056 m`, `>= 4.5 mm` clearance) $\to$ **`seed=37` recovered (`6/10`)**. |
| **`low_friction_slip` (`seed=27`)** | Dropped during transport at `(0.6641, 0.1438, 0.375) m`, `1.6 cm` from `uncertain_bin_front` (`y=0.160..0.180`). Closed half-block + pad thickness (`0.020+0.016 m`) overlaps wall (`-0.0024 m`) without wrist-yaw DOF. | **Slip $\to$ Physical Collision Limit** | Correctly caught by `CollisionChecker` $\to$ `FAILED_SAFE_STOP` (`no unsafe retry`). |
| **`low_friction_slip` (`seed=47`, `seed=97`)** | Pinching under `mu=0.020` ejected block sideways: `seed=47` exited `task_bounds` `(0.8109, -0.4006)`; `seed=97` settled at `(0.7703, -0.2289)` (`0.899 m > 0.850 m` reach $\to$ `IK failed 0.0509 m`). | **Slip $\to$ Workspace / Reach Limit** | `DetectionValidator` / `IK` + stationary-target guard trigger immediate `FAILED_SAFE_STOP`. |
| **`low_friction_slip` (`seed=57`)** | Block dropped mid-air during `TRANSPORT` directly inside target `defect_bin` `(0.4160, 0.3473)` (`xy_err=0.0383 m > 0.035 m` slot tol). `DEFAULT_BIN_ZONES` blocks picking inside walled bins. | **Slip $\to$ Bin Boundary Limit** | Halts safely via `FAILED_SAFE_STOP` without inflating tolerance metrics. |

---

## 3. Uncertainty Summary (`tools/wilson_ci.py`, 95% Wilson CIs)

- **`60`-part scenarios (`proposed`, `c57b89f`):** `nominal_randomised`, `false_positive_bin`, and `missed_detection` all measure `60/60` (`100.000%`, `95% CI [93.983%, 100.000%]`), separating cleanly from `false_positive_bin` `baseline` (`48/60 = 80.000% [68.218%, 88.171%]`) and `missed_detection` `baseline` (`49/60 = 81.667% [70.080%, 89.442%]`).
- **`10`-part scenarios:** `localisation_offset` separates cleanly (`10/10 [72.247%, 100.000%]` vs `0/10 [0.000%, 27.753%]`), while `low_friction_slip` (`6/10 [31.267%, 83.182%]` vs `0/10 [0.000%, 27.753%]`) retains wide binomial uncertainty due to `N = 10`.
