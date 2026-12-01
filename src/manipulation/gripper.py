"""Parallel-jaw gripper controller for symmetric opening/closing in MuJoCo."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import time
from typing import Any

import mujoco

from manipulation.config import GripperConfig

logger = logging.getLogger(__name__)


class GripperLimitError(ValueError):
    """Raised when a commanded gripper width violates physical opening bounds."""


@dataclass(frozen=True)
class GripperStatus:
    """Telemetry and outcome for a gripper actuation command."""

    success: bool
    aborted: bool
    target_width_m: float
    actual_width_m: float
    width_error_m: float
    left_finger_m: float
    right_finger_m: float
    reached: bool
    steps_executed: int
    reason: str


class GripperController:
    """Controls a symmetric tendon-coupled parallel-jaw gripper in SI metres."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        config: GripperConfig | None = None,
    ) -> None:
        self.model = model
        self.data = data
        self.config = config or GripperConfig(
            joints=("left_finger_joint", "right_finger_joint"),
            finger_pad_geoms=("left_finger_pad", "right_finger_pad"),
            actuator="gripper_motor",
            tendon="gripper_tendon",
            min_width_m=0.0,
            max_width_m=0.090,
            open_width_m=0.080,
            close_width_m=0.0,
            width_tolerance_m=0.002,
            velocity_tolerance_m_s=0.005,
            default_move_duration_s=0.8,
            max_settle_steps=600,
            finger_length_m=0.070,
            finger_thickness_m=0.016,
            finger_height_m=0.028,
        )

        self.joint_ids: list[int] = []
        self.qpos_adrs: list[int] = []
        self.dof_adrs: list[int] = []
        for jname in self.config.joints:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid == -1:
                raise ValueError(f"Gripper joint '{jname}' not found in model")
            self.joint_ids.append(jid)
            self.qpos_adrs.append(int(model.jnt_qposadr[jid]))
            self.dof_adrs.append(int(model.jnt_dofadr[jid]))

        self.actuator_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, self.config.actuator
        )
        if self.actuator_id == -1:
            raise ValueError(f"Gripper actuator '{self.config.actuator}' not found in model")

        self.tendon_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_TENDON, self.config.tendon
        )
        if self.tendon_id == -1:
            raise ValueError(f"Gripper tendon '{self.config.tendon}' not found in model")

        if model.actuator_ctrllimited[self.actuator_id]:
            lo, hi = model.actuator_ctrlrange[self.actuator_id]
            self.ctrl_min_m = max(float(lo), self.config.min_width_m)
            self.ctrl_max_m = min(float(hi), self.config.max_width_m)
        else:
            self.ctrl_min_m = self.config.min_width_m
            self.ctrl_max_m = self.config.max_width_m

    def validate_width_m(self, width_m: float) -> tuple[bool, str]:
        """Check whether ``width_m`` is finite and within physical opening limits."""
        if not math.isfinite(width_m):
            return False, f"Non-finite gripper width: {width_m!r}"
        if width_m < self.ctrl_min_m - 1e-9 or width_m > self.ctrl_max_m + 1e-9:
            return (
                False,
                f"Gripper width {width_m:.4f} m outside limits "
                f"[{self.ctrl_min_m:.4f}, {self.ctrl_max_m:.4f}] m",
            )
        return True, "Valid gripper width"

    def get_finger_positions_m(self) -> tuple[float, float]:
        """Return ``(left_finger_m, right_finger_m)`` slide positions in metres."""
        return (
            float(self.data.qpos[self.qpos_adrs[0]]),
            float(self.data.qpos[self.qpos_adrs[1]]),
        )

    def get_opening_width_m(self) -> float:
        """Return current inner jaw opening width in metres (sum of symmetric slides)."""
        left_m, right_m = self.get_finger_positions_m()
        return left_m + right_m

    def get_opening_velocity_m_s(self) -> float:
        """Return combined jaw opening/closing speed in m/s."""
        return float(
            self.data.qvel[self.dof_adrs[0]] + self.data.qvel[self.dof_adrs[1]]
        )

    def is_at_target(self, target_width_m: float) -> bool:
        """Return True if opening width is within configured tolerance of target."""
        return (
            abs(self.get_opening_width_m() - float(target_width_m))
            <= self.config.width_tolerance_m
        )

    def set_configuration_width_m(self, width_m: float) -> float:
        """Snap gripper fingers and actuator target cleanly to ``width_m``."""
        ok, msg = self.validate_width_m(width_m)
        if not ok:
            raise GripperLimitError(msg)
        clamped = min(max(float(width_m), self.ctrl_min_m), self.ctrl_max_m)
        half = 0.5 * clamped
        self.data.qpos[self.qpos_adrs[0]] = half
        self.data.qpos[self.qpos_adrs[1]] = half
        self.data.qvel[self.dof_adrs[0]] = 0.0
        self.data.qvel[self.dof_adrs[1]] = 0.0
        self.data.ctrl[self.actuator_id] = clamped
        mujoco.mj_forward(self.model, self.data)
        return clamped

    def set_target_width_m(self, width_m: float) -> float:
        """Validate limits and write the gripper actuator target width in metres."""
        ok, msg = self.validate_width_m(width_m)
        if not ok:
            raise GripperLimitError(msg)
        clamped = min(max(float(width_m), self.ctrl_min_m), self.ctrl_max_m)
        self.data.ctrl[self.actuator_id] = clamped
        return clamped

    def move_to_width_m(
        self,
        target_width_m: float,
        duration_s: float | None = None,
        viewer: Any = None,
        realtime: bool = False,
        settle_steps: int | None = None,
    ) -> GripperStatus:
        """Smoothly actuate the gripper toward ``target_width_m`` and settle."""
        ok, msg = self.validate_width_m(target_width_m)
        if not ok:
            raise GripperLimitError(msg)

        target = min(max(float(target_width_m), self.ctrl_min_m), self.ctrl_max_m)
        start = self.get_opening_width_m()
        move_duration = (
            self.config.default_move_duration_s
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
                return self._build_status(
                    target, steps_executed, aborted=True, reason="Viewer closed during gripper motion"
                )
            u = step_idx / ramp_steps
            alpha = 0.5 * (1.0 - math.cos(math.pi * u))
            self.data.ctrl[self.actuator_id] = start + (target - start) * alpha
            mujoco.mj_step(self.model, self.data)
            steps_executed += 1
            if viewer is not None:
                viewer.sync()
            if realtime:
                time.sleep(dt)

        self.data.ctrl[self.actuator_id] = target
        for _ in range(max_settle):
            if viewer is not None and not viewer.is_running():
                return self._build_status(
                    target, steps_executed, aborted=True, reason="Viewer closed during gripper settle"
                )
            mujoco.mj_step(self.model, self.data)
            steps_executed += 1
            if viewer is not None:
                viewer.sync()
            if realtime:
                time.sleep(dt)

            if (
                self.is_at_target(target)
                and abs(self.get_opening_velocity_m_s())
                <= self.config.velocity_tolerance_m_s
            ):
                break

        return self._build_status(target, steps_executed, aborted=False, reason=None)

    def _build_status(
        self,
        target_width_m: float,
        steps_executed: int,
        aborted: bool,
        reason: str | None,
    ) -> GripperStatus:
        left_m, right_m = self.get_finger_positions_m()
        actual = left_m + right_m
        err = actual - target_width_m
        reached = abs(err) <= self.config.width_tolerance_m
        if reason is None:
            if reached:
                msg = f"Gripper reached target width {actual:.4f} m"
            else:
                msg = (
                    f"Gripper stopped at {actual:.4f} m "
                    f"(target {target_width_m:.4f} m; blocked or unloaded limit)"
                )
        else:
            msg = reason
        return GripperStatus(
            success=(not aborted) and reached,
            aborted=aborted,
            target_width_m=target_width_m,
            actual_width_m=actual,
            width_error_m=err,
            left_finger_m=left_m,
            right_finger_m=right_m,
            reached=reached,
            steps_executed=steps_executed,
            reason=msg,
        )

    def open(
        self,
        width_m: float | None = None,
        duration_s: float | None = None,
        viewer: Any = None,
        realtime: bool = False,
    ) -> GripperStatus:
        """Open the gripper to ``width_m`` (or configured ``open_width_m``)."""
        target = self.config.open_width_m if width_m is None else float(width_m)
        return self.move_to_width_m(
            target, duration_s=duration_s, viewer=viewer, realtime=realtime
        )

    def close(
        self,
        target_width_m: float | None = None,
        duration_s: float | None = None,
        viewer: Any = None,
        realtime: bool = False,
    ) -> GripperStatus:
        """Close the gripper toward ``target_width_m`` (default ``close_width_m``)."""
        target = (
            self.config.close_width_m
            if target_width_m is None
            else float(target_width_m)
        )
        return self.move_to_width_m(
            target, duration_s=duration_s, viewer=viewer, realtime=realtime
        )
