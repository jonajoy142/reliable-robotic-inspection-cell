"""Forward and inverse kinematics for the 3-DOF inspection manipulator.

Coordinate convention
---------------------
- World frame: ``+X`` points forward toward the inspection table, ``+Y`` points
  laterally to the left, and ``+Z`` points vertically upward (ground at ``Z = 0``).
- Joint order and axes:
  1. ``base_yaw_joint`` rotates around world ``+Z`` (right-hand rule: positive
     yaw rotates the arm's local ``+X`` axis toward world ``+Y``).
  2. ``shoulder_joint`` rotates around the yaw-rotated local ``+Y`` axis
     (positive angle pitches ``+X`` downward toward ``-Z``).
  3. ``elbow_joint`` rotates around the yaw-rotated local ``+Y`` axis.
- Relationship between local arm plane and world frame:
  In the rotated arm plane at yaw ``q_0``, radial reach ``r`` and local height
  ``z_rel`` map to world ``(X, Y, Z)`` via ``X = x_base + r cos(q_0)``,
  ``Y = y_base + r sin(q_0)``, and ``Z = z_shoulder + z_rel``. The 3 DOF position
  ``tool_tip`` in 3D space without independent 3D orientation control.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import Sequence

import mujoco
import numpy as np

from manipulation.config import IKConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JointLimits:
    """Joint names and angular limits (in radians) extracted from MuJoCo."""

    names: tuple[str, ...]
    lower_rad: np.ndarray
    upper_rad: np.ndarray

    def clamp(self, angles_rad: Sequence[float] | np.ndarray) -> np.ndarray:
        """Clamp joint angles into ``[lower_rad, upper_rad]``."""
        arr = np.asarray(angles_rad, dtype=float)
        if arr.shape != self.lower_rad.shape:
            raise ValueError(
                f"Expected {self.lower_rad.shape[0]} joint angles, got shape {arr.shape}"
            )
        return np.clip(arr, self.lower_rad, self.upper_rad)

    def check(self, angles_rad: Sequence[float] | np.ndarray) -> tuple[bool, str]:
        """Validate finite angles against configured joint limits."""
        arr = np.asarray(angles_rad, dtype=float)
        if arr.shape != self.lower_rad.shape:
            return (
                False,
                f"Expected {self.lower_rad.shape[0]} joint angles, got shape {arr.shape}",
            )
        if not np.all(np.isfinite(arr)):
            return False, f"Non-finite joint angles: {arr.tolist()}"

        for name, angle, lo, hi in zip(
            self.names, arr, self.lower_rad, self.upper_rad
        ):
            if angle < lo or angle > hi:
                return (
                    False,
                    f"Joint '{name}' angle {angle:.4f} rad ({np.degrees(angle):.2f} deg) "
                    f"outside limits [{lo:.4f}, {hi:.4f}] rad "
                    f"([{np.degrees(lo):.2f}, {np.degrees(hi):.2f}] deg)",
                )
        return True, "Within joint limits"


@dataclass(frozen=True)
class IKResult:
    """Structured result from the Damped Least Squares IK solver."""

    converged: bool
    joint_angles_rad: np.ndarray
    joint_angles_deg: np.ndarray
    achieved_position: np.ndarray
    target_position: np.ndarray
    position_error_m: float
    iterations: int
    reason: str


class ForwardKinematics:
    """MuJoCo-backed forward kinematics and site Jacobian evaluation."""

    def __init__(
        self,
        model: mujoco.MjModel,
        site_name: str = "tool_tip",
        joint_names: Sequence[str] = (
            "base_yaw_joint",
            "shoulder_joint",
            "elbow_joint",
        ),
    ) -> None:
        self.model = model
        self.site_name = site_name
        self.joint_names = tuple(joint_names)

        self.site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, site_name
        )
        if self.site_id == -1:
            raise ValueError(f"End-effector site '{site_name}' not found in model")

        joint_ids: list[int] = []
        qpos_adrs: list[int] = []
        dof_adrs: list[int] = []
        lowers: list[float] = []
        uppers: list[float] = []

        for name in self.joint_names:
            jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jnt_id == -1:
                raise ValueError(f"Joint '{name}' not found in model")
            joint_ids.append(jnt_id)
            qpos_adrs.append(int(model.jnt_qposadr[jnt_id]))
            dof_adrs.append(int(model.jnt_dofadr[jnt_id]))
            if model.jnt_limited[jnt_id]:
                lowers.append(float(model.jnt_range[jnt_id, 0]))
                uppers.append(float(model.jnt_range[jnt_id, 1]))
            else:
                lowers.append(-np.inf)
                uppers.append(np.inf)

        self.joint_ids = np.asarray(joint_ids, dtype=int)
        self.qpos_adrs = np.asarray(qpos_adrs, dtype=int)
        self.dof_adrs = np.asarray(dof_adrs, dtype=int)
        self._limits = JointLimits(
            names=self.joint_names,
            lower_rad=np.asarray(lowers, dtype=float),
            upper_rad=np.asarray(uppers, dtype=float),
        )
        self._scratch_data = mujoco.MjData(model)

    @property
    def num_joints(self) -> int:
        """Return the number of controlled robot joints."""
        return len(self.joint_names)

    @property
    def joint_limits(self) -> JointLimits:
        """Return joint limits read directly from the MuJoCo model."""
        return self._limits

    def get_actual_joint_positions(self, data: mujoco.MjData) -> np.ndarray:
        """Read current robot joint angles in radians from ``data.qpos``."""
        return np.asarray(data.qpos[self.qpos_adrs], dtype=float).copy()

    def get_joint_world_anchor(self, joint_index: int = 0) -> np.ndarray:
        """Return the world-frame anchor point of the specified robot joint."""
        mujoco.mj_resetData(self.model, self._scratch_data)
        mujoco.mj_forward(self.model, self._scratch_data)
        return np.asarray(
            self._scratch_data.xanchor[self.joint_ids[joint_index]], dtype=float
        ).copy()

    def compute_ee_position(self, data: mujoco.MjData) -> np.ndarray:
        """Run ``mj_forward`` on ``data`` and return world-frame ``tool_tip`` XYZ (m)."""
        mujoco.mj_forward(self.model, data)
        return np.asarray(data.site_xpos[self.site_id], dtype=float).copy()

    def evaluate(
        self,
        joint_angles_rad: Sequence[float] | np.ndarray,
        data: mujoco.MjData | None = None,
    ) -> np.ndarray:
        """Compute world-frame ``tool_tip`` XYZ (m) for given joint angles (rad).

        Uses an internal scratch ``MjData`` if ``data`` is omitted so caller
        simulation state is not modified.
        """
        angles = np.asarray(joint_angles_rad, dtype=float)
        if angles.shape != (self.num_joints,):
            raise ValueError(
                f"Expected {self.num_joints} joint angles, got shape {angles.shape}"
            )
        if not np.all(np.isfinite(angles)):
            raise ValueError(f"Non-finite joint angles: {angles.tolist()}")

        target_data = self._scratch_data if data is None else data
        mujoco.mj_resetData(self.model, target_data)
        target_data.qpos[self.qpos_adrs] = angles
        return self.compute_ee_position(target_data)

    def compute_site_jacobian(self, data: mujoco.MjData) -> np.ndarray:
        """Return the ``3 x n_joints`` translational site Jacobian in world coordinates."""
        jacp = np.zeros((3, self.model.nv), dtype=float)
        mujoco.mj_jacSite(self.model, data, jacp, None, self.site_id)
        return jacp[:, self.dof_adrs].copy()


class InverseKinematicsSolver:
    """Numerical Damped Least Squares (DLS) IK solver using MuJoCo site Jacobians."""

    _PLANAR_ARM_FALLBACKS: tuple[tuple[float, float], ...] = (
        (-0.35, 0.70),
        (0.35, -0.70),
        (-0.70, 1.20),
        (0.0, 0.80),
    )

    def __init__(
        self,
        kinematics: ForwardKinematics,
        damping: float = 0.05,
        tolerance_m: float = 0.002,
        max_iterations: int = 200,
        max_step_rad: float = 0.15,
    ) -> None:
        if damping <= 0.0:
            raise ValueError("damping must be positive")
        if tolerance_m <= 0.0:
            raise ValueError("tolerance_m must be positive")
        if max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        if max_step_rad <= 0.0:
            raise ValueError("max_step_rad must be positive")

        self.kinematics = kinematics
        self.damping = float(damping)
        self.tolerance_m = float(tolerance_m)
        self.max_iterations = int(max_iterations)
        self.max_step_rad = float(max_step_rad)
        self._scratch_data = mujoco.MjData(kinematics.model)
        self._base_anchor_xy = kinematics.get_joint_world_anchor(0)[:2]

    @classmethod
    def from_config(
        cls, kinematics: ForwardKinematics, config: IKConfig
    ) -> InverseKinematicsSolver:
        """Construct an IK solver from ``IKConfig``."""
        return cls(
            kinematics=kinematics,
            damping=config.damping,
            tolerance_m=config.tolerance_m,
            max_iterations=config.max_iterations,
            max_step_rad=config.max_step_rad,
        )

    def _validate_solution(
        self, target: np.ndarray, q_rad: np.ndarray, iterations: int
    ) -> IKResult:
        """Validate candidate joint angles with FK and joint limits."""
        limits = self.kinematics.joint_limits
        limits_ok, limit_msg = limits.check(q_rad)
        achieved = self.kinematics.evaluate(q_rad, self._scratch_data)
        err = float(np.linalg.norm(target - achieved))

        if limits_ok and err <= self.tolerance_m:
            return IKResult(
                converged=True,
                joint_angles_rad=q_rad.copy(),
                joint_angles_deg=np.degrees(q_rad),
                achieved_position=achieved,
                target_position=target.copy(),
                position_error_m=err,
                iterations=iterations,
                reason=(
                    f"Converged within {self.tolerance_m:.4f} m "
                    f"in {iterations} iterations"
                ),
            )

        at_limit = np.any(
            np.isclose(q_rad, limits.lower_rad, atol=1e-4)
            | np.isclose(q_rad, limits.upper_rad, atol=1e-4)
        )
        if not limits_ok:
            reason = f"Solution violated joint limits: {limit_msg}"
        elif at_limit:
            reason = (
                f"Target unreachable or constrained by joint limits "
                f"(final error {err:.4f} m)"
            )
        else:
            reason = (
                f"Did not converge within {iterations} iterations "
                f"(final error {err:.4f} m)"
            )

        return IKResult(
            converged=False,
            joint_angles_rad=q_rad.copy(),
            joint_angles_deg=np.degrees(q_rad),
            achieved_position=achieved,
            target_position=target.copy(),
            position_error_m=err,
            iterations=iterations,
            reason=reason,
        )

    def _run_dls(self, target: np.ndarray, seed_rad: np.ndarray) -> IKResult:
        """Execute a single DLS trajectory from ``seed_rad``."""
        limits = self.kinematics.joint_limits
        q = limits.clamp(seed_rad)
        eye = np.eye(self.kinematics.num_joints, dtype=float)
        lambda_sq = self.damping ** 2

        best_q = q.copy()
        best_pos = self.kinematics.evaluate(q, self._scratch_data)
        best_err = float(np.linalg.norm(target - best_pos))

        iterations = 0
        for iteration in range(1, self.max_iterations + 1):
            current_pos = self.kinematics.evaluate(q, self._scratch_data)
            error_vec = target - current_pos
            error_norm = float(np.linalg.norm(error_vec))

            if error_norm < best_err:
                best_err = error_norm
                best_q = q.copy()

            if error_norm <= self.tolerance_m:
                return self._validate_solution(target, q, iterations)

            iterations = iteration
            jac = self.kinematics.compute_site_jacobian(self._scratch_data)
            # Solve (J^T J + lambda^2 I) dq = J^T e without inverting matrices.
            normal_matrix = jac.T @ jac + lambda_sq * eye
            rhs = jac.T @ error_vec

            if float(np.linalg.norm(rhs)) < 1e-8:
                break

            dq = np.linalg.solve(normal_matrix, rhs)
            max_component = float(np.max(np.abs(dq)))
            if max_component > self.max_step_rad:
                dq = dq * (self.max_step_rad / max_component)

            next_q = limits.clamp(q + dq)
            if float(np.linalg.norm(next_q - q)) < 1e-9:
                q = next_q
                break
            q = next_q

        final_result = self._validate_solution(target, q, iterations)
        if final_result.converged:
            return final_result

        if best_err < final_result.position_error_m:
            return self._validate_solution(target, best_q, iterations)
        return final_result

    def _fallback_seeds_for_target(self, target: np.ndarray) -> list[np.ndarray]:
        """Generate deterministic non-singular fallback seeds oriented toward target."""
        n = self.kinematics.num_joints
        if n == 2:
            return [np.asarray(pair, dtype=float) for pair in self._PLANAR_ARM_FALLBACKS]

        dx = float(target[0] - self._base_anchor_xy[0])
        dy = float(target[1] - self._base_anchor_xy[1])
        yaw_hint = math.atan2(dy, dx) if (abs(dx) > 1e-6 or abs(dy) > 1e-6) else 0.0

        seeds: list[np.ndarray] = []
        for shoulder_s, elbow_s in self._PLANAR_ARM_FALLBACKS:
            seed = np.zeros(n, dtype=float)
            seed[0] = yaw_hint
            seed[1] = shoulder_s
            seed[2] = elbow_s
            seeds.append(seed)
        return seeds

    def solve(
        self,
        target_position: Sequence[float] | np.ndarray,
        initial_angles_rad: Sequence[float] | np.ndarray | None = None,
        try_fallback_seeds: bool = True,
    ) -> IKResult:
        """Solve for joint angles that place ``tool_tip`` at ``target_position``."""
        target = np.asarray(target_position, dtype=float)
        if target.shape != (3,):
            raise ValueError(f"target_position must have shape (3,), got {target.shape}")
        if not np.all(np.isfinite(target)):
            raise ValueError(f"target_position must be finite, got {target.tolist()}")

        limits = self.kinematics.joint_limits
        seed = (
            np.zeros(self.kinematics.num_joints, dtype=float)
            if initial_angles_rad is None
            else limits.clamp(initial_angles_rad)
        )

        best_result = self._run_dls(target, seed)
        if best_result.converged or not try_fallback_seeds:
            return best_result

        for fallback in self._fallback_seeds_for_target(target):
            candidate = self._run_dls(target, fallback)
            if candidate.converged:
                return candidate
            if candidate.position_error_m < best_result.position_error_m:
                best_result = candidate

        logger.info("IK failed for target %s: %s", target.tolist(), best_result.reason)
        return best_result
