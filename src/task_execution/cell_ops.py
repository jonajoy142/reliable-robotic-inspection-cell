"""Adapter exposing ``FixtureTaskCell`` primitives as ``FixtureOps`` for the M19 tree.

Mirrors the stage logic of ``FixtureTaskCell.run_trial`` (Phase C parameters).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from perception.frames import InspectionFrameTree
from task_execution.fixture_tree import Observation


class CellOps:
    def __init__(self, cell: Any, bracket_xy_m=(0.46, -0.10), bracket_yaw_deg=0.0, fixture_yaw_deg=0.0) -> None:
        self.cell = cell
        cell.reset_scene(bracket_xy_m=bracket_xy_m, bracket_yaw_deg=bracket_yaw_deg, fixture_yaw_deg=fixture_yaw_deg)
        c = cell
        self._tree0 = InspectionFrameTree.from_mujoco(
            c.model, c.data,
            fixture_body=str(c.fixture_cfg["body_name"]),
            marker_body=str(c.fixture_cfg["marker_body_name"]),
            component_body=str(c.bracket_cfg["body_name"]),
        )
        self._init_z = float(self._tree0.T_world_component.translation_m[2])
        self._bracket = None
        self._fix_xyz = None
        self._fix_yaw = 0.0
        p6 = c.arm_type == "6dof" and c._use_grasp_stability  # noqa: SLF001
        self._cap = 0.65 if p6 else None
        self._clr = 0.0005 if p6 else float(c.pp_cfg["place_clearance_m"])
        self._close = 0.35 if p6 else 0.25
        self._lift = 0.75 if p6 else 0.45
        self._grasp_z = float(c.pp_cfg["table_surface_z_m"]) + float(c.bracket_cfg["half_height_m"]) + float(
            c.bracket_cfg["grasp_z_offset_m"]
        )

    def _mv(self, xyz, yaw, dur, collide=True):
        ok, _, reason = self.cell._move_to_pose(  # noqa: SLF001
            np.array(xyz), yaw, dur, abort_on_collision=collide, max_joint_speed_rad_s=self._cap
        )
        return ok, reason

    def observe(self) -> None:
        self.cell.controller.move_to_rad(self.cell._observe_q, duration_s=0.45)  # noqa: SLF001
        self.cell.gripper.open(duration_s=0.15)

    def localise(self) -> Observation:
        c = self.cell
        frame = c.camera.capture_rgbd(c.data, include_segmentation=False)
        b = c.localiser.estimate_bracket_pose(frame)
        m = c.localiser.estimate_marker_pose(frame)
        if not (b.found and b.position_world_m is not None and b.yaw_rad is not None):
            return Observation(False)
        self._bracket = b
        if m.found and m.T_camera_marker is not None:
            T = self._tree0.T_world_base @ self._tree0.fixture_from_camera_marker(m.T_camera_marker)
        else:
            T = self._tree0.T_world_fixture
        self._fix_xyz, self._fix_yaw = T.translation_m, T.yaw_rad
        return Observation(True)

    def grasp(self) -> tuple[bool, str]:
        c, b = self.cell, self._bracket
        xy, yaw = b.position_world_m[:2], b.yaw_rad
        pp = c.pp_cfg
        for z, dur in ((self._grasp_z + float(pp["approach_height_m"]), float(pp["move_duration_s"])), (self._grasp_z, 0.45)):
            ok, reason = self._mv([xy[0], xy[1], z], yaw, dur)
            if not ok:
                return False, reason
        c.gripper.close(duration_s=self._close)
        c._step_wait(int(pp["grasp_settle_steps"]))  # noqa: SLF001
        ok, reason = self._mv([xy[0], xy[1], self._grasp_z + float(pp["lift_height_m"])], yaw, self._lift)
        if not ok:
            return False, reason
        gain = float(c.data.qpos[c._bracket_qadr + 2]) - self._init_z  # noqa: SLF001
        if gain < float(pp["min_lift_gain_m"]):
            return False, f"Missed grasp (lift gain {gain * 1000:.1f} mm)"
        return True, ""

    def transit(self) -> tuple[bool, str]:
        pp = self.cell.pp_cfg
        x, y = self._fix_xyz[:2]
        return self._mv([x, y, self._grasp_z + self._clr + float(pp["approach_height_m"])], self._fix_yaw, float(pp["move_duration_s"]))

    def place(self) -> tuple[bool, str]:
        c = self.cell
        x, y = self._fix_xyz[:2]
        ok, reason = self._mv([x, y, self._grasp_z + self._clr], self._fix_yaw, 0.50)
        if not ok:
            return False, reason
        c.gripper.open(duration_s=0.20)
        c._step_wait(int(c.pp_cfg["release_settle_steps"]))  # noqa: SLF001
        self._mv([x, y, self._grasp_z + self._clr + float(c.pp_cfg["approach_height_m"])], self._fix_yaw, 0.40, collide=False)
        c.controller.move_to_rad(c._observe_q, duration_s=0.45)  # noqa: SLF001
        return True, ""

    def verify(self) -> tuple[bool, str]:
        c = self.cell
        self.metrics = c.verifier.verify(
            c.data,
            swept_clearances_mm=tuple(float(v) for v in c.fixture_cfg["swept_clearances_mm"]),
            yaw_tolerance_deg=float(c.fixture_cfg["yaw_tolerance_deg"]),
            tight_yaw_tolerance_deg=float(c.fixture_cfg["tight_yaw_tolerance_deg"]),
        )
        ok = bool(self.metrics.clearance_pass.get("5.0mm", False))
        return ok, "" if ok else "placement outside 5.0 mm gate"

    def release_and_retreat(self) -> None:
        self.cell.gripper.open(duration_s=0.15)
        self.observe()

    def recalibrate(self) -> bool:
        return False  # operator-flag semantics: pause automated placement (M16 decides final semantics)

    def safe_halt(self) -> None:
        self.cell.gripper.open(duration_s=0.15)
