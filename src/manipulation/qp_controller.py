"""M21 task-space resolved-rate QP controller with a control-barrier-function (CBF) safety envelope.

Every control tick solves

    min_dq  1/2 ||W (J dq - v*)||^2 + 1/2 lam ||dq||^2
    s.t.    max(-dq_max, (q_lo - q)/dt) <= dq <= min(dq_max, (q_hi - q)/dt)      (joint velocity / position limits)
            grad_h_i(p)^T J_p dq + alpha h_i(p) >= 0                              (CBF: h_i_dot + alpha h_i >= 0)

``v*`` is the desired task twist, ``J`` the site Jacobian. ``dq = 0`` is always feasible while every
``h_i >= 0`` and ``q`` is inside its limits, so the safe fallback is a stop. Solved with SciPy SLSQP
(n <= 6 variables, no new dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import mujoco
import numpy as np
from scipy.optimize import minimize

from manipulation.kinematics import desired_vertical_gripper_rotation, rotation_error_vector


# --------------------------------------------------------------------------- barriers
class Barrier:
    """Scalar barrier ``h(p) >= 0`` on the tool-tip position (safe set = {h >= 0})."""

    name = "barrier"

    def h(self, p: np.ndarray) -> float:  # pragma: no cover - interface
        raise NotImplementedError

    def grad(self, p: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass(frozen=True)
class HalfSpaceBarrier(Barrier):
    """``h = n.p - d`` (n is normalised): keeps ``p`` on the +n side of the plane."""

    normal: tuple[float, float, float]
    offset: float
    name: str = "halfspace"

    def _n(self) -> np.ndarray:
        n = np.asarray(self.normal, dtype=float)
        return n / np.linalg.norm(n)

    def h(self, p: np.ndarray) -> float:
        return float(self._n() @ p - self.offset)

    def grad(self, p: np.ndarray) -> np.ndarray:
        return self._n()


@dataclass(frozen=True)
class SphereBarrier(Barrier):
    """Keep-out sphere: ``h = ||p - c|| - r`` (distance function, unit-norm gradient)."""

    center: tuple[float, float, float]
    radius: float
    name: str = "sphere"

    def h(self, p: np.ndarray) -> float:
        return float(np.linalg.norm(p - np.asarray(self.center)) - self.radius)

    def grad(self, p: np.ndarray) -> np.ndarray:
        d = p - np.asarray(self.center)
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])


def workspace_box_barriers(lo: Sequence[float], hi: Sequence[float]) -> list[HalfSpaceBarrier]:
    """Six half-spaces enclosing the axis-aligned workspace box ``[lo, hi]``."""
    out: list[HalfSpaceBarrier] = []
    for i, ax in enumerate("xyz"):
        e = np.zeros(3)
        e[i] = 1.0
        out.append(HalfSpaceBarrier(tuple(e), float(lo[i]), name=f"ws_{ax}_min"))
        out.append(HalfSpaceBarrier(tuple(-e), -float(hi[i]), name=f"ws_{ax}_max"))
    return out


# --------------------------------------------------------------------------- QP
@dataclass(frozen=True)
class QPSolution:
    dq: np.ndarray
    success: bool
    fallback: bool  # True when the optimiser failed and the safe stop (clipped) was returned
    active_cbf: tuple[str, ...] = ()


def joint_step_bounds(q, q_lo, q_hi, dq_max, dt) -> tuple[np.ndarray, np.ndarray]:
    """Per-joint ``dq`` box enforcing both velocity limits and one-step position limits."""
    q, q_lo, q_hi, dq_max = (np.asarray(a, dtype=float) for a in (q, q_lo, q_hi, dq_max))
    lo = np.clip((q_lo - q) / dt, -dq_max, dq_max)
    hi = np.clip((q_hi - q) / dt, -dq_max, dq_max)
    lo = np.minimum(lo, hi)  # a state outside a limit is only pushed back toward it
    return lo, hi


def cbf_rows(p, jac_pos, barriers: Sequence[Barrier], alpha: float):
    """Linear CBF rows ``A dq >= b`` with ``A = grad_h^T J_p`` and ``b = -alpha h``."""
    if not barriers:
        return np.zeros((0, jac_pos.shape[1])), np.zeros(0), []
    A = np.vstack([b.grad(p) @ jac_pos for b in barriers])
    hv = np.array([b.h(p) for b in barriers])
    return A, -alpha * hv, hv


def solve_velocity_qp(
    jac,
    v_des,
    q,
    q_lo,
    q_hi,
    dq_max,
    dt: float,
    *,
    task_weight=None,
    damping: float = 1e-4,
    A_ineq=None,
    b_ineq=None,
    cbf_names: Sequence[str] = (),
) -> QPSolution:
    """Solve the resolved-rate QP (see module docstring)."""
    jac = np.asarray(jac, dtype=float)
    v_des = np.asarray(v_des, dtype=float)
    n = jac.shape[1]
    w = np.ones(jac.shape[0]) if task_weight is None else np.asarray(task_weight, dtype=float)
    Jw = jac * w[:, None]
    vw = v_des * w
    H = Jw.T @ Jw + damping * np.eye(n)
    g = -Jw.T @ vw
    lo, hi = joint_step_bounds(q, q_lo, q_hi, dq_max, dt)
    cons = []
    A = np.zeros((0, n)) if A_ineq is None else np.asarray(A_ineq, dtype=float)
    b = np.zeros(0) if b_ineq is None else np.asarray(b_ineq, dtype=float)
    if len(b):
        cons.append({"type": "ineq", "fun": lambda x: A @ x - b, "jac": lambda x: A})
    x0 = np.clip(np.zeros(n), lo, hi)
    res = minimize(
        lambda x: 0.5 * x @ H @ x + g @ x,
        x0,
        jac=lambda x: H @ x + g,
        bounds=list(zip(lo, hi)),
        constraints=cons,
        method="SLSQP",
        options={"maxiter": 60, "ftol": 1e-12},
    )
    dq = np.clip(res.x, lo, hi)
    ok = bool(res.success) and (len(b) == 0 or float(np.min(A @ dq - b)) >= -1e-6)
    fallback = False
    if not ok:  # safe stop: zero velocity satisfies all rows when h >= 0 and q in limits
        dq = np.clip(np.zeros(n), lo, hi)
        fallback = True
    names = ()
    if len(b):
        slack = A @ dq - b
        names = tuple(cbf_names[i] for i in range(len(b)) if i < len(cbf_names) and slack[i] < 1e-6)
    return QPSolution(dq, ok, fallback, names)


# --------------------------------------------------------------------------- controller
@dataclass
class QPControllerConfig:
    control_dt_s: float = 0.008  # one QP per 4 physics steps
    dq_max_rad_s: float = 1.0
    kp: float = 6.0  # task-space P gain (1/s) on position error
    k_rot: float = 4.0
    v_max_m_s: float = 0.25
    rot_weight: float = 0.3
    damping: float = 1e-4
    cbf_alpha: float = 8.0  # CBF class-K gain
    limit_margin_rad: float = math.radians(1.0)
    pos_tol_m: float = 5e-4
    timeout_s: float = 6.0


@dataclass
class QPMoveResult:
    success: bool
    reason: str
    steps: int
    final_error_m: float
    min_h: float  # smallest barrier value of the COMMANDED state (>= 0: envelope never violated)
    max_abs_dq: float
    min_limit_margin_rad: float  # smallest distance to a joint limit (>= 0: never violated)
    fallbacks: int
    active_cbf: set = field(default_factory=set)
    min_h_actual: float = math.inf  # same, for the measured tip (includes actuator tracking error)


class QPTaskController:
    """Drives a ``RobotController``'s position actuators with QP-resolved joint velocities."""

    def __init__(self, controller, barriers: Sequence[Barrier] = (), config: QPControllerConfig | None = None, viewer=None):
        self.viewer = viewer  # optional MuJoCo viewer: synced after every physics step
        self.ctl = controller
        self.model, self.data, self.fk = controller.model, controller.data, controller.kinematics
        self.barriers = list(barriers)
        self.cfg = config or QPControllerConfig()
        lim = self.fk.joint_limits
        m = self.cfg.limit_margin_rad
        self.q_lo = np.maximum(lim.lower_rad, controller.ctrl_lower_rad) + m
        self.q_hi = np.minimum(lim.upper_rad, controller.ctrl_upper_rad) - m
        self.dq_max = np.full(self.fk.num_joints, float(self.cfg.dq_max_rad_s))
        self._q_cmd: np.ndarray | None = None
        self._substeps = max(1, int(round(self.cfg.control_dt_s / float(self.model.opt.timestep))))
        self.dt = self._substeps * float(self.model.opt.timestep)
        self.fallbacks = 0
        self.min_h = math.inf
        self.min_h_actual = math.inf
        self.max_abs_dq = 0.0
        self.min_limit_margin = math.inf
        self.active: set = set()

    def begin(self) -> None:
        """Latch the command at the measured configuration (call at the start of each motion)."""
        self._q_cmd = self.ctl.get_actual_joint_positions_rad()

    def tip(self) -> np.ndarray:
        return np.asarray(self.data.site_xpos[self.fk.site_id], dtype=float).copy()

    def step(self, target_xyz, yaw_rad: float | None = 0.0, v_ff=None, collision=None) -> QPSolution:
        """One control tick toward ``target_xyz`` (plus optional feed-forward ``v_ff``); advances physics."""
        if self._q_cmd is None:
            self.begin()
        cfg = self.cfg
        mujoco.mj_forward(self.model, self.data)
        p = self.tip()  # measured tip: drives the task error
        use_rot = yaw_rad is not None and self.fk.num_joints >= 6
        # Barrier + Jacobian are evaluated at the COMMANDED configuration (the virtual state the QP integrates),
        # so h(q_cmd) >= 0 is a hard guarantee even though the position actuators lag the command.
        p_cmd, _ = self.fk.evaluate_pose(self._q_cmd)
        scratch = self.fk._scratch_data  # noqa: SLF001
        jac = self.fk.compute_pose_jacobian(scratch) if use_rot else self.fk.compute_site_jacobian(scratch)
        v = cfg.kp * (np.asarray(target_xyz, dtype=float) - p)
        if v_ff is not None:
            v = v + np.asarray(v_ff, dtype=float)
        sp = float(np.linalg.norm(v))
        if sp > cfg.v_max_m_s:
            v *= cfg.v_max_m_s / sp
        w = None
        if use_rot:
            cur = np.asarray(self.data.site_xmat[self.fk.site_id], dtype=float).reshape(3, 3)
            w_des = cfg.k_rot * rotation_error_vector(desired_vertical_gripper_rotation(float(yaw_rad)), cur)
            v = np.concatenate([v, w_des])
            w = np.array([1.0, 1.0, 1.0, cfg.rot_weight, cfg.rot_weight, cfg.rot_weight])
        jp = jac[:3]
        A, b, hv = cbf_rows(p_cmd, jp, self.barriers, cfg.cbf_alpha)
        names = [bar.name for bar in self.barriers]
        sol = solve_velocity_qp(
            jac, v, self._q_cmd, self.q_lo, self.q_hi, self.dq_max, self.dt,
            task_weight=w, damping=cfg.damping, A_ineq=A, b_ineq=b, cbf_names=names,
        )
        self.fallbacks += int(sol.fallback)
        self.active.update(sol.active_cbf)
        self._q_cmd = np.clip(self._q_cmd + sol.dq * self.dt, self.q_lo, self.q_hi)
        self.ctl.set_target_rad(self._q_cmd)
        for _ in range(self._substeps):
            mujoco.mj_step(self.model, self.data)
            if self.viewer is not None:
                self.viewer.sync()
            if collision is not None:
                collision()
        self.max_abs_dq = max(self.max_abs_dq, float(np.max(np.abs(sol.dq))))
        qn = self.ctl.get_actual_joint_positions_rad()
        self.min_limit_margin = min(
            self.min_limit_margin, float(np.min(np.minimum(qn - self.fk.joint_limits.lower_rad, self.fk.joint_limits.upper_rad - qn)))
        )
        if len(hv):
            p_next, _ = self.fk.evaluate_pose(self._q_cmd)
            self.min_h = min(self.min_h, float(min(bar.h(p_next) for bar in self.barriers)))
            self.min_h_actual = min(self.min_h_actual, float(min(bar.h(self.tip()) for bar in self.barriers)))
        return sol

    def move_to(self, target_xyz, yaw_rad: float | None = 0.0, continue_command: bool = False) -> QPMoveResult:
        """Servo to ``target_xyz`` until within ``pos_tol_m`` or ``timeout_s``.

        ``continue_command``: keep integrating from the previous command instead of re-latching to the measured pose
        (a re-latch right after a contact phase snaps the setpoint back by the contact deflection: a visible jerk)."""
        self.fallbacks, self.min_h, self.min_h_actual, self.max_abs_dq = 0, math.inf, math.inf, 0.0
        self.min_limit_margin, self.active = math.inf, set()
        if not (continue_command and self._q_cmd is not None):
            self.begin()
        target = np.asarray(target_xyz, dtype=float)
        n = int(self.cfg.timeout_s / self.dt)
        err = float("inf")
        steps = 0
        for steps in range(1, n + 1):
            if self.viewer is not None and not self.viewer.is_running():
                return QPMoveResult(False, "viewer closed", steps, float(np.linalg.norm(self.tip() - target)), self.min_h,
                                    self.max_abs_dq, self.min_limit_margin, self.fallbacks, set(self.active), self.min_h_actual)
            self.step(target, yaw_rad)
            err = float(np.linalg.norm(self.tip() - target))
            if err <= self.cfg.pos_tol_m:
                break
        ok = err <= self.cfg.pos_tol_m
        if not ok and self.active:
            reason = f"stopped by CBF ({', '.join(sorted(self.active))}); residual {err * 1000:.1f} mm"
        else:
            reason = "OK" if ok else f"timeout; residual {err * 1000:.1f} mm"
        return QPMoveResult(
            ok, reason, steps, err, self.min_h, self.max_abs_dq, self.min_limit_margin, self.fallbacks, set(self.active),
            self.min_h_actual,
        )
