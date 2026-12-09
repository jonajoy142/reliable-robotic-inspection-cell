# Methods and Safety

Mathematical reference for the estimation, safety and contact layers. Simulation only.

## 1. Subpixel SE(2) fit and pose covariance

State `θ = [x, y, ψ]`. A soft-box indicator plus datum-dot model is rendered into the image; the stacked pixel residual `r(θ) ∈ ℝᵐ` is minimised by damped Gauss-Newton (bounded to ±15 mm / ±15°), with finite-difference Jacobian `J = ∂r/∂θ`:

```
θ ← θ − (JᵀJ + λI)⁻¹ Jᵀ r
σ_r² = rᵀr / (m − 3)
Σ    = σ_r² (JᵀJ)⁻¹            (undamped, at θ̂; 3×3 over [x, y, ψ])
σ_xy = 1000 · sqrt(λ_max(Σ[:2,:2]))  [mm]
```

Caveat: adjacent pixels are correlated, so the closed form is optimistic; σ is a *relative* indicator that responds to texture and occlusion. Rejected fits yield `Σ = ∞`. Marker residual = planar distance between the measured marker and the calibrated `T_world_fixture · T_fixture_marker`.

## 2. Fixed-lag information filter

The part is static (`Q = 0`), so the EKF reduces to an information sum over the last `L = 8` measurements, with `R_k = Σ_fit,k + diag(σ_n², σ_n², σ_ψ²)`:

```
Λ = Σ_k R_k⁻¹        P = Λ⁻¹        x̂ = x_ref + P Σ_k R_k⁻¹ wrap(z_k − x_ref)
```

Equivalent to the recursive update `K = P⁻(P⁻+R)⁻¹, x⁺ = x⁻ + K·wrap(z − x⁻), P⁺ = (I−K)P⁻` (unit-tested). For `n` equal independent measurements `σ⁺ = σ/√n`. The Gate compares σ with the placement clearance budget (0.5 mm in the 6-DOF profile) and the marker residual with a 1 mm drift threshold; the filter is reset whenever the part moves.

## 3. Resolved-rate QP with control barrier functions

Each tick (8 ms) over the joint-velocity increment `dq`:

```
min  ½‖W(J dq − v*)‖² + ½λ‖dq‖²
s.t. max(−dq_max, (q_lo − q)/dt) ≤ dq ≤ min(dq_max, (q_hi − q)/dt)     joint velocity + position limits
     ∇hᵢ(p)ᵀ J_p dq + α hᵢ(p) ≥ 0                                      CBF per barrier
```

`v* = [k_p(p* − p); k_r·rotvec(R*Rᵀ)]` (position + vertical-tool hold), clipped to `v_max`; solved with SciPy SLSQP (n ≤ 6).

**CBF.** Safe set `C = {p : hᵢ(p) ≥ 0}`. If `ḣ + αh ≥ 0` then `h(t) ≥ h(0)e^{−αt} ≥ 0` (forward invariance). Barriers: six workspace half-spaces `h = n·p − d`, keep-out spheres `h = ‖p − c‖ − r`. `dq = 0` satisfies every row while `h ≥ 0`, so a solver failure falls back to a safe stop (counted).

**Evaluated on the commanded state.** `h`, `∇h`, `J` use `q_cmd`, the virtual state the QP integrates. Using the measured tip let actuator lag carry the arm 39 mm through the floor barrier; on `q_cmd` the guarantee is exact (`min h_cmd ≥ 0` in tests) and the measured tip deviates only by tracking error (≥ −4 mm in tests, reported separately as `min_h_actual`).

## 4. Impedance insertion, wrench and slip monitors

Per axis, commanded offset `x`, force error `f`, semi-implicit Euler: `M ẍ + D ẋ + K x = f`.

* **Z (force regulation, K = 0):** `f = F_z − F_preload` (2 N); `ẋ = f/D`, D = 150 N·s/m.
* **XY (compliance, K = 150 N/m, D = 60):** `f = F_xy`; the tool yields along contact force.
* **Spiral search** after contact with no progress for 0.15 s: pitch 1 mm, 1.5 rev/s, bounded at 4 mm.
* **Wrench:** `Σ mj_contactForce` over part–fixture contacts, rotated by the contact frame and sign-corrected by geom order; torque about the part COM `Σ r × f + t`. Unit-tested: a resting part reads `F_z = mg` upward.
* **Slip:** part pose in the tool frame latched at insertion start; residual = translation (mm) and `acos((tr(R₀ᵀR) − 1)/2)` (deg).

| Guard | Limit | BT result |
|---|---|---|
| contact force | 12 N (lateral 8 N) | `Jam` → `FAILED_SAFE_STOP` (no retry into a jammed fixture) |
| search exhausted / timeout | 4 mm / 8 s | `Jam` → `FAILED_SAFE_STOP` |
| in-hand slip | 2 mm or 4° | `Slip` → put back, re-grasp, re-place (1×), then stop |

**Known limits.** The wrench is simulator ground truth for fixture contacts, not a modelled F/T sensor. Compliance prevents force build-up but does not centre the part in its ±5 mm pocket. Outcomes near the capture boundary (≈ 8–10 mm lateral error) are contact-dynamics sensitive.
