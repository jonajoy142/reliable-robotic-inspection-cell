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

    def evaluate_pose(
        self,
        joint_angles_rad: Sequence[float] | np.ndarray,
        data: mujoco.MjData | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute world-frame ``(position_m (3,), rotation_matrix (3, 3))`` for ``tool_tip``."""
        target_data = self._scratch_data if data is None else data
        pos = self.evaluate(joint_angles_rad, data=target_data)
        rot = np.asarray(target_data.site_xmat[self.site_id], dtype=float).reshape(3, 3).copy()
        return pos, rot

    def compute_pose_jacobian(self, data: mujoco.MjData) -> np.ndarray:
        """Return the ``6 x n_joints`` spatial Jacobian ``[J_pos; J_rot]`` in world frame."""
        jacp = np.zeros((3, self.model.nv), dtype=float)
        jacr = np.zeros((3, self.model.nv), dtype=float)
        mujoco.mj_jacSite(self.model, data, jacp, jacr, self.site_id)
        return np.vstack([jacp[:, self.dof_adrs], jacr[:, self.dof_adrs]]).copy()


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
        cls,
        kinematics: ForwardKinematics,
        config: IKConfig,
    ) -> PoseInverseKinematicsSolver:
        """Construct a 6-DOF pose IK solver from ``IKConfig``."""
        return cls(
            kinematics=kinematics,
            damping=config.damping,
            position_tolerance_m=config.tolerance_m,
            orientation_tolerance_deg=config.orientation_tolerance_deg,
            max_iterations=config.max_iterations,
            max_step_rad=config.max_step_rad,
        )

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


def rotation_error_vector(target_rot: np.ndarray, current_rot: np.ndarray) -> np.ndarray:
    """Compute shortest-path 3D axis-angle rotation error ``r_err`` aligning ``current_rot`` to ``target_rot``."""
    r_err = np.asarray(target_rot, dtype=float) @ np.asarray(current_rot, dtype=float).T
    quat = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(quat, r_err.reshape(9))
    if quat[0] < 0.0:
        quat = -quat
    sin_half = float(np.linalg.norm(quat[1:4]))
    cos_half = float(np.clip(quat[0], -1.0, 1.0))
    if sin_half < 1e-12:
        return np.zeros(3, dtype=float)
    angle = 2.0 * math.atan2(sin_half, cos_half)
    return (angle / sin_half) * quat[1:4]


def desired_vertical_gripper_rotation(yaw_rad: float) -> np.ndarray:
    """Return ``3 x 3`` world rotation with tool pointing down (``-Z``) at finger yaw ``yaw_rad``."""
    return desired_tilted_gripper_rotation(yaw_rad=yaw_rad, tilt_rad=0.0)


def desired_tilted_gripper_rotation(yaw_rad: float, tilt_rad: float = 0.0) -> np.ndarray:
    """Return ``3 x 3`` world rotation tilting tool ``+X`` outward by ``tilt_rad`` at horizontal jaw ``yaw_rad``.

    Keeping ``tool_y = [-sin(yaw), cos(yaw), 0]`` guarantees opposing parallel-jaw fingers
    remain at equal world height ``Z`` across non-zero pitch relaxations.
    """
    c_y = math.cos(float(yaw_rad))
    s_y = math.sin(float(yaw_rad))
    c_t = math.cos(float(tilt_rad))
    s_t = math.sin(float(tilt_rad))
    tool_x = np.array([s_t * c_y, s_t * s_y, -c_t], dtype=float)
    tool_y = np.array([-s_y, c_y, 0.0], dtype=float)
    tool_z = np.array([c_t * c_y, c_t * s_y, s_t], dtype=float)
    return np.column_stack((tool_x, tool_y, tool_z))


@dataclass(frozen=True)
class PoseIKResult:
    """Structured result from the full-pose 6-DOF Damped Least Squares IK solver."""

    converged: bool
    joint_angles_rad: np.ndarray
    joint_angles_deg: np.ndarray
    achieved_position: np.ndarray
    achieved_rotation: np.ndarray
    target_position: np.ndarray
    target_rotation: np.ndarray
    position_error_m: float
    orientation_error_deg: float
    min_singular_value: float
    iterations: int
    reason: str


class PoseInverseKinematicsSolver:
    """6-DOF full-pose Damped Least Squares IK solver matching ``tool_tip`` position and orientation."""

    _ARM_FALLBACKS: tuple[tuple[float, float], ...] = (
        (-0.55, 1.15),
        (-0.35, 0.70),
        (-0.85, 1.55),
        (-1.20, 2.05),
        (-0.20, 0.45),
    )

    def __init__(
        self,
        kinematics: ForwardKinematics,
        damping: float = 0.04,
        position_tolerance_m: float = 0.0005,
        orientation_tolerance_deg: float = 0.50,
        rotation_weight: float = 0.35,
        max_iterations: int = 250,
        max_step_rad: float = 0.15,
    ) -> None:
        if kinematics.num_joints < 6:
            raise ValueError(
                f"PoseInverseKinematicsSolver requires >= 6 joints, got {kinematics.num_joints}"
            )
        self.kinematics = kinematics
        self.damping = float(damping)
        self.position_tolerance_m = float(position_tolerance_m)
        self.orientation_tolerance_deg = float(orientation_tolerance_deg)
        self.rotation_weight = float(rotation_weight)
        self.max_iterations = int(max_iterations)
        self.max_step_rad = float(max_step_rad)
        self._scratch_data = mujoco.MjData(kinematics.model)
        self._base_anchor_xy = kinematics.get_joint_world_anchor(0)[:2]

    @classmethod
    def from_config(
        cls,
        kinematics: ForwardKinematics,
        config: IKConfig,
    ) -> PoseInverseKinematicsSolver:
        """Construct a 6-DOF pose IK solver from ``IKConfig``."""
        return cls(
            kinematics=kinematics,
            damping=config.damping,
            position_tolerance_m=config.tolerance_m,
            orientation_tolerance_deg=config.orientation_tolerance_deg,
            max_iterations=config.max_iterations,
            max_step_rad=config.max_step_rad,
        )

    def _validate_pose(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_rad: np.ndarray,
        iterations: int,
    ) -> PoseIKResult:
        limits = self.kinematics.joint_limits
        limits_ok, limit_msg = limits.check(q_rad)
        pos, rot = self.kinematics.evaluate_pose(q_rad, self._scratch_data)
        jac = self.kinematics.compute_pose_jacobian(self._scratch_data)
        svals = np.linalg.svd(jac, compute_uv=False)
        min_sv = float(np.min(svals)) if svals.size else 0.0

        pos_err = float(np.linalg.norm(target_pos - pos))
        rot_vec = rotation_error_vector(target_rot, rot)
        ori_err_deg = math.degrees(float(np.linalg.norm(rot_vec)))
        converged = (
            limits_ok
            and pos_err <= self.position_tolerance_m
            and ori_err_deg <= self.orientation_tolerance_deg
        )
        if converged:
            reason = f"Converged (pos={pos_err * 1000.0:.3f} mm, ori={ori_err_deg:.3f} deg) in {iterations} iters"
        elif not limits_ok:
            reason = f"Solution violated joint limits: {limit_msg}"
        else:
            reason = (
                f"Did not converge within {iterations} iterations "
                f"(pos={pos_err * 1000.0:.3f} mm, ori={ori_err_deg:.3f} deg)"
            )
        return PoseIKResult(
            converged=converged,
            joint_angles_rad=q_rad.copy(),
            joint_angles_deg=np.degrees(q_rad),
            achieved_position=pos,
            achieved_rotation=rot,
            target_position=target_pos.copy(),
            target_rotation=target_rot.copy(),
            position_error_m=pos_err,
            orientation_error_deg=ori_err_deg,
            min_singular_value=min_sv,
            iterations=iterations,
            reason=reason,
        )

    def _run_dls(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        seed_rad: np.ndarray,
    ) -> PoseIKResult:
        limits = self.kinematics.joint_limits
        q = limits.clamp(seed_rad)
        eye = np.eye(self.kinematics.num_joints, dtype=float)
        lambda_sq = self.damping ** 2
        w_vec = np.array([1.0, 1.0, 1.0, self.rotation_weight, self.rotation_weight, self.rotation_weight])

        best_q = q.copy()
        best_cost = float("inf")
        iterations = 0

        for it in range(1, self.max_iterations + 1):
            pos, rot = self.kinematics.evaluate_pose(q, self._scratch_data)
            p_err = target_pos - pos
            r_err = rotation_error_vector(target_rot, rot)
            pos_norm = float(np.linalg.norm(p_err))
            ori_deg = math.degrees(float(np.linalg.norm(r_err)))
            cost = pos_norm + self.rotation_weight * float(np.linalg.norm(r_err))
            if cost < best_cost:
                best_cost = cost
                best_q = q.copy()

            if pos_norm <= self.position_tolerance_m and ori_deg <= self.orientation_tolerance_deg:
                return self._validate_pose(target_pos, target_rot, q, iterations)

            iterations = it
            jac = self.kinematics.compute_pose_jacobian(self._scratch_data)
            jac_w = jac * w_vec[:, None]
            err_w = np.concatenate([p_err, r_err]) * w_vec

            normal_mat = jac_w.T @ jac_w + lambda_sq * eye
            rhs = jac_w.T @ err_w
            if float(np.linalg.norm(rhs)) < 1e-9:
                break

            dq = np.linalg.solve(normal_mat, rhs)
            max_comp = float(np.max(np.abs(dq)))
            if max_comp > self.max_step_rad:
                dq = dq * (self.max_step_rad / max_comp)
            next_q = limits.clamp(q + dq)
            if float(np.linalg.norm(next_q - q)) < 1e-9:
                q = next_q
                break
            q = next_q

        res = self._validate_pose(target_pos, target_rot, q, iterations)
        if res.converged:
            return res
        best_res = self._validate_pose(target_pos, target_rot, best_q, iterations)
        cur_score = res.position_error_m + 0.01 * math.radians(res.orientation_error_deg)
        best_score = best_res.position_error_m + 0.01 * math.radians(best_res.orientation_error_deg)
        return best_res if best_score < cur_score else res

    def _fallback_seeds(self, target_pos: np.ndarray, target_rot: np.ndarray) -> list[np.ndarray]:
        dx = float(target_pos[0] - self._base_anchor_xy[0])
        dy = float(target_pos[1] - self._base_anchor_xy[1])
        base_yaw = math.atan2(dy, dx) if (abs(dx) > 1e-6 or abs(dy) > 1e-6) else 0.0
        # Target palm normal points along target_rot[:, 2] in world XY.
        tool_z = target_rot[:, 2]
        desired_yaw = math.atan2(float(tool_z[1]), float(tool_z[0]))
        yaw_diff = (base_yaw - desired_yaw + math.pi) % (2.0 * math.pi) - math.pi

        seeds: list[np.ndarray] = []
        for sh, el in self._ARM_FALLBACKS:
            wp = 0.5 * math.pi - (sh + el)
            q = np.zeros(self.kinematics.num_joints, dtype=float)
            q[0] = base_yaw
            q[1] = sh
            q[2] = el
            q[3] = 0.0
            q[4] = wp
            q[5] = yaw_diff
            seeds.append(q)
        return seeds

    def solve(
        self,
        target_position: Sequence[float] | np.ndarray,
        target_rotation: np.ndarray,
        initial_angles_rad: Sequence[float] | np.ndarray | None = None,
        try_fallback_seeds: bool = True,
    ) -> PoseIKResult:
        """Solve 6-DOF full pose IK matching position ``(3,)`` and rotation ``(3, 3)``."""
        t_pos = np.asarray(target_position, dtype=float)
        t_rot = np.asarray(target_rotation, dtype=float)
        if t_pos.shape != (3,) or t_rot.shape != (3, 3):
            raise ValueError("target_position must be (3,) and target_rotation must be (3, 3)")
        if not np.all(np.isfinite(t_pos)) or not np.all(np.isfinite(t_rot)):
            raise ValueError("Target pose contains non-finite values")

        limits = self.kinematics.joint_limits
        seed = (
            np.zeros(self.kinematics.num_joints, dtype=float)
            if initial_angles_rad is None
            else limits.clamp(initial_angles_rad)
        )
        best = self._run_dls(t_pos, t_rot, seed)
        if best.converged or not try_fallback_seeds:
            return best

        for fb in self._fallback_seeds(t_pos, t_rot):
            cand = self._run_dls(t_pos, t_rot, fb)
            if cand.converged:
                return cand
            cand_score = cand.position_error_m + 0.01 * math.radians(cand.orientation_error_deg)
            best_score = best.position_error_m + 0.01 * math.radians(best.orientation_error_deg)
            if cand_score < best_score:
                best = cand
        return best
