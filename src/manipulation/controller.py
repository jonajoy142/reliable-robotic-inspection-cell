"""Reusable joint-space position controller for the MuJoCo inspection arm."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import time
from typing import Any, Sequence

import mujoco
import numpy as np

from manipulation.collision_checker import CollisionChecker
from manipulation.config import ControllerConfig
from manipulation.kinematics import ForwardKinematics

logger = logging.getLogger(__name__)


class JointLimitError(ValueError):
    """Raised when a commanded joint target violates model joint or actuator limits."""


@dataclass(frozen=True)
class MoveResult:
    """Outcome and tracking telemetry for a controlled joint-space motion."""

    success: bool
    aborted: bool
    target_angles_rad: np.ndarray
    actual_angles_rad: np.ndarray
    tracking_error_rad: np.ndarray
    max_error_rad: float
    steps_executed: int
    reason: str


class RobotController:
    """Smooth position controller for shoulder and elbow MuJoCo actuators."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        kinematics: ForwardKinematics | None = None,
        actuator_names: Sequence[str] = (
            "base_yaw_motor",
            "shoulder_motor",
            "elbow_motor",
        ),
        config: ControllerConfig | None = None,
    ) -> None:
        self.model = model
        self.data = data
        self.kinematics = kinematics or ForwardKinematics(model)
        self.actuator_names = tuple(actuator_names)
        self.config = config or ControllerConfig(
            default_step_duration_s=2.0,
            position_tolerance_rad=0.005,
            velocity_tolerance_rad_s=0.005,
            max_settle_steps=1500,
        )

        if len(self.actuator_names) != self.kinematics.num_joints:
            raise ValueError(
                "Number of actuators must match number of controlled joints"
            )

        actuator_ids: list[int] = []
        ctrl_lowers: list[float] = []
        ctrl_uppers: list[float] = []
        for name in self.actuator_names:
            act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if act_id == -1:
                raise ValueError(f"Actuator '{name}' not found in model")
            actuator_ids.append(act_id)
            if model.actuator_ctrllimited[act_id]:
                ctrl_lowers.append(float(model.actuator_ctrlrange[act_id, 0]))
                ctrl_uppers.append(float(model.actuator_ctrlrange[act_id, 1]))
            else:
                ctrl_lowers.append(-np.inf)
                ctrl_uppers.append(np.inf)

        self.actuator_ids = np.asarray(actuator_ids, dtype=int)
        self.ctrl_lower_rad = np.asarray(ctrl_lowers, dtype=float)
        self.ctrl_upper_rad = np.asarray(ctrl_uppers, dtype=float)

    def validate_joint_limits_rad(
        self, target_rad: Sequence[float] | np.ndarray
    ) -> tuple[bool, str]:
        """Verify that ``target_rad`` satisfies both joint and actuator limits."""
        ok, msg = self.kinematics.joint_limits.check(target_rad)
        if not ok:
            return False, msg

        arr = np.asarray(target_rad, dtype=float)
        for name, angle, lo, hi in zip(
            self.actuator_names, arr, self.ctrl_lower_rad, self.ctrl_upper_rad
        ):
            if angle < lo or angle > hi:
                return (
                    False,
                    f"Actuator '{name}' target {angle:.4f} rad "
                    f"outside ctrlrange [{lo:.4f}, {hi:.4f}] rad",
                )
        return True, "Valid joint and actuator target"

    def get_actual_joint_positions_rad(self) -> np.ndarray:
        """Return actual joint positions in radians."""
        return self.kinematics.get_actual_joint_positions(self.data)

    def get_actual_joint_positions_deg(self) -> np.ndarray:
        """Return actual joint positions in degrees."""
        return np.degrees(self.get_actual_joint_positions_rad())

    def get_actual_joint_velocities_rad_s(self) -> np.ndarray:
        """Return actual joint velocities in rad/s."""
        return np.asarray(
            self.data.qvel[self.kinematics.dof_adrs], dtype=float
        ).copy()

    def get_end_effector_position(self) -> np.ndarray:
        """Return current world-frame ``tool_tip`` XYZ coordinates (metres)."""
        return self.kinematics.compute_ee_position(self.data)

    def set_configuration_rad(
        self, angles_rad: Sequence[float] | np.ndarray
    ) -> np.ndarray:
        """Snap simulation state and targets to a validated joint configuration."""
        ok, reason = self.validate_joint_limits_rad(angles_rad)
        if not ok:
            raise JointLimitError(reason)

        arr = np.asarray(angles_rad, dtype=float)
        self.data.qpos[self.kinematics.qpos_adrs] = arr
        self.data.qvel[self.kinematics.dof_adrs] = 0.0
        self.data.ctrl[self.actuator_ids] = arr
        mujoco.mj_forward(self.model, self.data)
        return arr.copy()

    def set_configuration_deg(
        self, angles_deg: Sequence[float] | np.ndarray
    ) -> np.ndarray:
        """Degree-based convenience wrapper for ``set_configuration_rad``."""
        return self.set_configuration_rad(np.radians(angles_deg))

    def set_target_rad(self, target_rad: Sequence[float] | np.ndarray) -> np.ndarray:
        """Validate limits and write actuator targets in radians."""
        ok, reason = self.validate_joint_limits_rad(target_rad)
        if not ok:
            raise JointLimitError(reason)
        arr = np.asarray(target_rad, dtype=float)
        self.data.ctrl[self.actuator_ids] = arr
        return arr.copy()

    def set_target_deg(self, target_deg: Sequence[float] | np.ndarray) -> np.ndarray:
        """Validate limits and write actuator targets from degree inputs."""
        return self.set_target_rad(np.radians(target_deg))

    @staticmethod
    def _smooth_fraction(linear_fraction: float) -> float:
        """Cosine easing (0 -> 1) to avoid abrupt initial/final target jumps."""
        clamped = min(max(linear_fraction, 0.0), 1.0)
        return 0.5 * (1.0 - math.cos(math.pi * clamped))

    def move_to_rad(
        self,
        target_rad: Sequence[float] | np.ndarray,
        duration_s: float | None = None,
        viewer: Any = None,
        realtime: bool = False,
        settle_steps: int | None = None,
        collision_checker: CollisionChecker | None = None,
        abort_on_collision: bool = False,
        start_from_command: bool = False,
    ) -> MoveResult:
        """Smoothly command the robot from its current pose to ``target_rad``.

        ``start_from_command``: ramp from the last commanded setpoint instead of the measured pose, so a hand-over
        from another controller (QP insertion, whose command leads the arm) has no one-step setpoint discontinuity."""
        ok, reason = self.validate_joint_limits_rad(target_rad)
        if not ok:
            raise JointLimitError(reason)

        target = np.asarray(target_rad, dtype=float).copy()
        start = (
            np.asarray(self.data.ctrl[self.actuator_ids], dtype=float).copy()
            if start_from_command
            else self.get_actual_joint_positions_rad()
        )
        move_duration = (
            self.config.default_step_duration_s
            if duration_s is None
            else float(duration_s)
        )
        max_settle = (
            self.config.max_settle_steps
            if settle_steps is None
            else int(settle_steps)
        )

        dt = float(self.model.opt.timestep)
        ramp_steps = max(1, int(round(max(move_duration, dt) / dt)))
        steps_executed = 0

        for step_idx in range(1, ramp_steps + 1):
            if viewer is not None and not viewer.is_running():
                actual = self.get_actual_joint_positions_rad()
                err = target - actual
                return MoveResult(
                    success=False,
                    aborted=True,
                    target_angles_rad=target,
                    actual_angles_rad=actual,
                    tracking_error_rad=err,
                    max_error_rad=float(np.max(np.abs(err))),
                    steps_executed=steps_executed,
                    reason="Viewer closed during motion",
                )

            alpha = self._smooth_fraction(step_idx / ramp_steps)
            intermediate = start + (target - start) * alpha
            self.data.ctrl[self.actuator_ids] = intermediate
            mujoco.mj_step(self.model, self.data)
            steps_executed += 1

            if collision_checker is not None and abort_on_collision:
                report = collision_checker.check_state(self.data)
                if not report.is_collision_free:
                    actual = self.get_actual_joint_positions_rad()
                    err = target - actual
                    logger.warning("Motion aborted due to collision: %s", report.summary)
                    return MoveResult(
                        success=False,
                        aborted=True,
                        target_angles_rad=target,
                        actual_angles_rad=actual,
                        tracking_error_rad=err,
                        max_error_rad=float(np.max(np.abs(err))),
                        steps_executed=steps_executed,
                        reason=f"Aborted on collision: {report.summary}",
                    )

            if viewer is not None:
                viewer.sync()
            if realtime:
                time.sleep(dt)

        ki_trim = float(self.config.integral_trim_gain_s_inv)
        max_trim = float(self.config.max_integral_trim_rad)
        ee_tol_m = self.config.cartesian_tolerance_m
        q_bias = np.zeros_like(target)
        ee_target = self.kinematics.evaluate(target) if ee_tol_m is not None else None

        self.data.ctrl[self.actuator_ids] = target
        for _ in range(max_settle):
            if viewer is not None and not viewer.is_running():
                actual = self.get_actual_joint_positions_rad()
                err = target - actual
                return MoveResult(
                    success=False,
                    aborted=True,
                    target_angles_rad=target,
                    actual_angles_rad=actual,
                    tracking_error_rad=err,
                    max_error_rad=float(np.max(np.abs(err))),
                    steps_executed=steps_executed,
                    reason="Viewer closed while settling",
                )

            if ki_trim > 0.0:
                actual_pre = self.get_actual_joint_positions_rad()
                vel_pre = self.get_actual_joint_velocities_rad_s()
                err_pre = target - actual_pre
                gate = (np.abs(vel_pre) <= 0.015) & (np.abs(err_pre) <= 0.01)
                q_bias = np.clip(
                    q_bias + ki_trim * dt * err_pre * gate,
                    -max_trim,
                    max_trim,
                )
                self.data.ctrl[self.actuator_ids] = np.clip(
                    target + q_bias,
                    self.ctrl_lower_rad,
                    self.ctrl_upper_rad,
                )

            mujoco.mj_step(self.model, self.data)
            steps_executed += 1

            if collision_checker is not None and abort_on_collision:
                report = collision_checker.check_state(self.data)
                if not report.is_collision_free:
                    actual = self.get_actual_joint_positions_rad()
                    err = target - actual
                    logger.warning("Motion aborted while settling: %s", report.summary)
                    return MoveResult(
                        success=False,
                        aborted=True,
                        target_angles_rad=target,
                        actual_angles_rad=actual,
                        tracking_error_rad=err,
                        max_error_rad=float(np.max(np.abs(err))),
                        steps_executed=steps_executed,
                        reason=f"Aborted on collision: {report.summary}",
                    )

            if viewer is not None:
                viewer.sync()
            if realtime:
                time.sleep(dt)

            actual = self.get_actual_joint_positions_rad()
            vel = self.get_actual_joint_velocities_rad_s()
            pos_err = float(np.max(np.abs(target - actual)))
            vel_err = float(np.max(np.abs(vel)))
            ee_ok = True
            if ee_tol_m is not None and ee_target is not None:
                ee_now = self.kinematics.compute_ee_position(self.data)
                ee_ok = float(np.linalg.norm(ee_now - ee_target)) <= float(ee_tol_m)
            if (
                pos_err <= self.config.position_tolerance_rad
                and vel_err <= self.config.velocity_tolerance_rad_s
                and ee_ok
            ):
                break

        actual = self.get_actual_joint_positions_rad()
        err = target - actual
        max_err = float(np.max(np.abs(err)))
        ee_err_final = 0.0
        ee_ok_final = True
        if ee_tol_m is not None and ee_target is not None:
            ee_now = self.kinematics.compute_ee_position(self.data)
            ee_err_final = float(np.linalg.norm(ee_now - ee_target))
            ee_ok_final = ee_err_final <= float(ee_tol_m)
        settled = (max_err <= self.config.position_tolerance_rad) and ee_ok_final
        if settled:
            msg = f"Reached target within {max_err:.4f} rad"
        elif max_err > self.config.position_tolerance_rad:
            msg = (
                f"Final tracking error {max_err:.4f} rad exceeds tolerance "
                f"{self.config.position_tolerance_rad:.4f} rad"
            )
        else:
            msg = (
                f"Final Cartesian error {ee_err_final:.5f} m exceeds tolerance "
                f"{float(ee_tol_m):.5f} m"
            )
        return MoveResult(
            success=settled,
            aborted=False,
            target_angles_rad=target,
            actual_angles_rad=actual,
            tracking_error_rad=err,
            max_error_rad=max_err,
            steps_executed=steps_executed,
            reason=msg,
        )

    def move_to_deg(
        self,
        target_deg: Sequence[float] | np.ndarray,
        duration_s: float | None = None,
        viewer: Any = None,
        realtime: bool = False,
        settle_steps: int | None = None,
        collision_checker: CollisionChecker | None = None,
        abort_on_collision: bool = False,
    ) -> MoveResult:
        """Degree-based convenience wrapper for ``move_to_rad``."""
        return self.move_to_rad(
            target_rad=np.radians(target_deg),
            duration_s=duration_s,
            viewer=viewer,
            realtime=realtime,
            settle_steps=settle_steps,
            collision_checker=collision_checker,
            abort_on_collision=abort_on_collision,
        )
