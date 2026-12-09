"""M21 compliant insertion: contact wrench sensing, in-hand slip residual, impedance law, insertion loop.

Impedance (admittance) law per axis, with ``x`` the commanded-pose offset and ``f`` the measured
contact-force error:

    M x'' + D x' + K x = f          (K = 0 gives pure force regulation: x' = f / D)

The position-controlled arm is commanded to ``nominal + x``, so the arm yields to contact instead of
building force. ``CompliantInserter`` wraps the final descent: force-regulated Z, compliant XY, a bounded
spiral search once the part is stalled on the fixture, and abort on excessive force, jam or slip.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Sequence

import mujoco
import numpy as np


# --------------------------------------------------------------------------- impedance law
@dataclass
class ImpedanceLaw:
    """Virtual mass-spring-damper integrated with semi-implicit Euler."""

    mass: float
    damping: float
    stiffness: float = 0.0
    limit: float = math.inf  # |x| clamp (m)
    x: float = 0.0
    v: float = 0.0

    def reset(self) -> None:
        self.x = self.v = 0.0

    def step(self, force_err: float, dt: float) -> float:
        a = (force_err - self.damping * self.v - self.stiffness * self.x) / self.mass
        self.v += a * dt
        nx = self.x + self.v * dt
        if abs(nx) > self.limit:
            nx = math.copysign(self.limit, nx)
            self.v = 0.0
        self.x = nx
        return self.x


# --------------------------------------------------------------------------- wrench
@dataclass(frozen=True)
class Wrench:
    force_n: np.ndarray  # net contact force on the part (world), N
    torque_nm: np.ndarray  # about the part COM (world), N m
    n_contacts: int

    @property
    def fz(self) -> float:
        return float(self.force_n[2])

    @property
    def lateral(self) -> float:
        return float(np.linalg.norm(self.force_n[:2]))

    @property
    def magnitude(self) -> float:
        return float(np.linalg.norm(self.force_n))


class ContactWrenchMonitor:
    """Net wrench on ``part_body`` from contacts with the given environment geoms (MuJoCo contacts)."""

    def __init__(self, model, data, part_body: str, env_geoms: Sequence[str]):
        self.model, self.data = model, data
        self.body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, part_body)
        if self.body_id < 0:
            raise ValueError(f"body '{part_body}' not found")
        self.part_geoms = {int(g) for g in range(model.ngeom) if int(model.geom_bodyid[g]) == self.body_id}
        self.env = set()
        for name in env_geoms:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid < 0:
                raise ValueError(f"geom '{name}' not found")
            self.env.add(int(gid))
        self._f = np.zeros(6)

    def read(self) -> Wrench:
        m, d = self.model, self.data
        com = np.asarray(d.xipos[self.body_id], dtype=float)
        force, torque, n = np.zeros(3), np.zeros(3), 0
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.part_geoms and g2 in self.env:
                sign = -1.0  # normal points geom1 -> geom2; force on geom2 is +n, on geom1 is -n
            elif g2 in self.part_geoms and g1 in self.env:
                sign = 1.0
            else:
                continue
            mujoco.mj_contactForce(m, d, i, self._f)
            R = np.asarray(c.frame, dtype=float).reshape(3, 3)
            f_w = sign * (R.T @ self._f[:3])
            t_w = sign * (R.T @ self._f[3:6])
            force += f_w
            torque += np.cross(np.asarray(c.pos, dtype=float) - com, f_w) + t_w
            n += 1
        return Wrench(force, torque, n)


# --------------------------------------------------------------------------- slip
class SlipMonitor:
    """In-hand slip residual: drift of the part pose expressed in the tool frame since grasp lock."""

    def __init__(self, model, data, tool_site: str, part_body: str):
        self.model, self.data = model, data
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tool_site)
        self.body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, part_body)
        self._ref: tuple[np.ndarray, np.ndarray] | None = None

    def _rel(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.data
        R_t = np.asarray(d.site_xmat[self.site_id], dtype=float).reshape(3, 3)
        R_b = np.asarray(d.xmat[self.body_id], dtype=float).reshape(3, 3)
        p = R_t.T @ (np.asarray(d.xpos[self.body_id]) - np.asarray(d.site_xpos[self.site_id]))
        return p, R_t.T @ R_b

    def lock(self) -> None:
        self._ref = self._rel()

    def residual(self) -> tuple[float, float]:
        """(translation slip mm, rotation slip deg) relative to the locked grasp."""
        if self._ref is None:
            return 0.0, 0.0
        p, R = self._rel()
        cos_a = float(np.clip((np.trace(self._ref[1].T @ R) - 1.0) / 2.0, -1.0, 1.0))
        return float(np.linalg.norm(p - self._ref[0]) * 1000.0), math.degrees(math.acos(cos_a))


# --------------------------------------------------------------------------- insertion
@dataclass
class InsertionConfig:
    compliant: bool = True  # False = stiff position-controlled descent (baseline, force logged only)
    descent_speed_m_s: float = 0.015
    f_contact_n: float = 1.0  # contact detected above this reaction force
    f_preload_n: float = 2.0  # regulated push force while searching / seating
    f_abort_n: float = 12.0  # excessive-force abort
    lateral_abort_n: float = 8.0
    slip_abort_mm: float = 2.0
    slip_abort_deg: float = 4.0
    z_mass: float = 0.5
    z_damping: float = 150.0  # N s/m  -> 2 N preload gives ~13 mm/s
    xy_mass: float = 0.5
    xy_damping: float = 60.0
    xy_stiffness: float = 150.0
    adm_limit_m: float = 0.004
    search_radius_m: float = 0.004
    search_pitch_m: float = 0.0010
    search_rate_hz: float = 1.5  # spiral revolutions / s
    stall_s: float = 0.15  # contact with no downward progress before the search starts
    seat_tol_m: float = 0.0006
    timeout_s: float = 8.0


@dataclass
class InsertionResult:
    success: bool
    kind: str  # "ok" | "jam" | "force" | "slip" | "motion"
    reason: str
    peak_force_n: float = 0.0
    peak_lateral_n: float = 0.0
    peak_slip_mm: float = 0.0
    steps: int = 0
    search_radius_used_m: float = 0.0
    final_z_err_m: float = 0.0
    trace: list = field(default_factory=list)  # (t, fz, lateral, slip_mm, z_m) every ~25 ms


class CompliantInserter:
    """Force-guarded final descent to ``seat_xyz`` using the QP task controller."""

    def __init__(
        self,
        qp,
        wrench: ContactWrenchMonitor,
        slip: SlipMonitor | None,
        cfg: InsertionConfig | None = None,
        on_step: Callable[[float], None] | None = None,
    ):
        self.qp, self.wrench, self.slip = qp, wrench, slip
        self.cfg = cfg or InsertionConfig()
        self.on_step = on_step  # test hook: called with sim time each tick (fault injection)

    def run(self, start_xyz, seat_xyz, yaw_rad: float = 0.0) -> InsertionResult:
        c, qp = self.cfg, self.qp
        dt = qp.dt
        seat = np.asarray(seat_xyz, dtype=float)
        nominal_xy = seat[:2].copy()
        z_ref = float(start_xyz[2])
        zlaw = ImpedanceLaw(c.z_mass, c.z_damping, 0.0, c.adm_limit_m)
        xlaw = ImpedanceLaw(c.xy_mass, c.xy_damping, c.xy_stiffness, c.adm_limit_m)
        ylaw = ImpedanceLaw(c.xy_mass, c.xy_damping, c.xy_stiffness, c.adm_limit_m)
        qp.begin()
        if self.slip is not None:
            self.slip.lock()
        res = InsertionResult(False, "jam", "")
        t, stall_t, search_t = 0.0, 0.0, None
        z_prev = float(qp.tip()[2])
        n_max = int(c.timeout_s / dt)

        def finish(ok, kind, reason):
            res.success, res.kind, res.reason = ok, kind, reason
            res.final_z_err_m = float(qp.tip()[2] - seat[2])
            return res

        for k in range(n_max):
            if qp.viewer is not None and not qp.viewer.is_running():
                res.steps = k
                return finish(False, "motion", "Aborted: viewer closed")
            w = self.wrench.read()
            slip_mm, slip_deg = self.slip.residual() if self.slip is not None else (0.0, 0.0)
            res.peak_force_n = max(res.peak_force_n, w.magnitude)
            res.peak_lateral_n = max(res.peak_lateral_n, w.lateral)
            res.peak_slip_mm = max(res.peak_slip_mm, slip_mm)
            if k % 3 == 0:
                res.trace.append((round(t, 4), w.fz, w.lateral, slip_mm, float(qp.tip()[2])))
            if slip_mm > c.slip_abort_mm or slip_deg > c.slip_abort_deg:
                return finish(False, "slip", f"Slip: part moved {slip_mm:.2f} mm / {slip_deg:.1f} deg in hand")
            if c.compliant and (w.magnitude > c.f_abort_n or w.lateral > c.lateral_abort_n):
                return finish(
                    False, "force",
                    f"Jam: contact force {w.magnitude:.1f} N (lateral {w.lateral:.1f} N) exceeds limit",
                )
            z_tip = float(qp.tip()[2])
            if z_tip <= seat[2] + c.seat_tol_m:
                res.steps = k
                return finish(True, "ok", "seated")

            contact = w.fz > c.f_contact_n
            stalled = contact and (z_prev - z_tip) < 0.1 * c.descent_speed_m_s * dt
            stall_t = stall_t + dt if stalled else 0.0
            if not c.compliant:  # stiff baseline: open-loop descent, force only logged
                z_ref = max(z_ref - c.descent_speed_m_s * dt, seat[2] - 0.004)
                target = np.array([nominal_xy[0], nominal_xy[1], z_ref])
                if stall_t >= 1.0:
                    res.steps = k
                    return finish(False, "jam", f"Jam: stiff descent stalled (peak {res.peak_force_n:.1f} N)")
            else:
                if search_t is None:
                    if not contact:
                        z_ref -= c.descent_speed_m_s * dt
                    if stall_t >= c.stall_s:
                        search_t = 0.0
                else:
                    search_t += dt
                z_ref = max(z_ref, seat[2] - c.adm_limit_m)
                # Z: force regulation (K=0): reaction above preload lifts the command, below pushes down.
                if contact or search_t is not None:
                    dz = zlaw.step(w.fz - c.f_preload_n, dt)
                else:
                    dz = zlaw.x
                dx = xlaw.step(float(w.force_n[0]), dt)
                dy = ylaw.step(float(w.force_n[1]), dt)
                sx = sy = 0.0
                if search_t is not None:
                    r = c.search_pitch_m * c.search_rate_hz * search_t
                    if r > c.search_radius_m:
                        res.steps = k
                        return finish(
                            False, "jam",
                            f"Jam: no insertion within {c.search_radius_m * 1000:.1f} mm search radius",
                        )
                    res.search_radius_used_m = max(res.search_radius_used_m, r)
                    phi = 2.0 * math.pi * c.search_rate_hz * search_t
                    sx, sy = r * math.cos(phi), r * math.sin(phi)
                target = np.array([nominal_xy[0] + sx + dx, nominal_xy[1] + sy + dy, z_ref + dz])
                target[2] = max(target[2], seat[2] - 0.001)
            z_prev = z_tip
            qp.step(target, yaw_rad)
            t += dt
            if self.on_step is not None:
                self.on_step(t)
        res.steps = n_max
        return finish(False, "jam", "Jam: insertion timed out")
