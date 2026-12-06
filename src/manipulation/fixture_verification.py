"""Independent ground-truth placement verification for M13 precision fixture task."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import mujoco
import numpy as np

from perception.frames import InspectionFrameTree, TransformSE3, pose_error_between


@dataclass(frozen=True)
class FixturePlacementMetrics:
    """Ground-truth placement error and clearance pass rates in the ``fixture`` frame."""

    xy_error_mm: float
    z_error_mm: float
    translation_error_mm: float
    signed_yaw_error_deg: float
    tilt_error_deg: float
    total_orientation_error_deg: float
    settled_speed_m_s: float
    in_support_contact: bool
    clearance_pass: dict[str, bool]
    tight_yaw_clearance_pass: dict[str, bool]
    actual_in_fixture_xyz_m: tuple[float, float, float]


class FixturePlacementVerifier:
    """Computes independent ground-truth placement errors in ``fixture`` frame."""

    def __init__(
        self,
        model: mujoco.MjModel,
        bracket_body: str = "machined_bracket",
        bracket_geom: str = "bracket_body_geom",
        fixture_body: str = "assembly_fixture",
        marker_body: str = "reference_marker",
        support_geom: str = "table_top",
        bracket_half_height_m: float = 0.016,
    ) -> None:
        self.model = model
        self.bracket_body = bracket_body
        self.bracket_geom = bracket_geom
        self.fixture_body = fixture_body
        self.marker_body = marker_body
        self.support_geom = support_geom
        self.bracket_half_height_m = float(bracket_half_height_m)

        self._bracket_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bracket_body)
        self._bracket_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, bracket_geom)
        self._support_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, support_geom)
        if self._bracket_body_id == -1 or self._bracket_geom_id == -1:
            raise ValueError(f"Bracket body/geom not found: {bracket_body}, {bracket_geom}")
        if self._support_geom_id == -1:
            raise ValueError(f"Support geom not found: {support_geom}")

    def _in_support_contact(self, data: mujoco.MjData) -> bool:
        for idx in range(int(data.ncon)):
            contact = data.contact[idx]
            pair = {int(contact.geom1), int(contact.geom2)}
            if self._bracket_geom_id in pair and self._support_geom_id in pair:
                return True
        return False

    def verify(
        self,
        data: mujoco.MjData,
        swept_clearances_mm: Sequence[float] = (5.0, 2.0, 1.0, 0.5),
        yaw_tolerance_deg: float = 5.0,
        tight_yaw_tolerance_deg: float = 2.0,
        max_z_error_mm: float = 3.0,
        max_tilt_deg: float = 3.0,
        max_settled_speed_m_s: float = 0.03,
    ) -> FixturePlacementMetrics:
        """Evaluate ground-truth bracket placement relative to ``assembly_fixture``."""
        tree = InspectionFrameTree.from_mujoco(
            self.model,
            data,
            fixture_body=self.fixture_body,
            marker_body=self.marker_body,
            component_body=self.bracket_body,
        )
        T_actual = tree.T_fixture_component
        if T_actual is None:
            raise RuntimeError("Bracket body transform missing from frame tree")

        T_target = TransformSE3.from_xyz_yaw(
            parent_frame="fixture",
            child_frame="component",
            xyz_m=(0.0, 0.0, self.bracket_half_height_m),
            yaw_rad=0.0,
        )
        trans_err_m, total_ori_deg, signed_yaw_deg = pose_error_between(T_actual, T_target)

        actual_xyz = T_actual.translation_m
        target_xyz = T_target.translation_m
        xy_error_mm = float(np.linalg.norm(actual_xyz[:2] - target_xyz[:2]) * 1000.0)
        z_error_mm = float((actual_xyz[2] - target_xyz[2]) * 1000.0)

        # Tilt of bracket +Z relative to fixture +Z.
        comp_z = T_actual.rotation[:, 2]
        tilt_error_deg = math.degrees(
            math.acos(float(np.clip(np.dot(comp_z, np.array([0.0, 0.0, 1.0])), -1.0, 1.0)))
        )

        lin_vel = np.asarray(data.cvel[self._bracket_body_id, 3:6], dtype=float)
        settled_speed = float(np.linalg.norm(lin_vel))
        support_contact = self._in_support_contact(data)

        physically_seated = (
            support_contact
            and settled_speed <= float(max_settled_speed_m_s)
            and abs(z_error_mm) <= float(max_z_error_mm)
            and tilt_error_deg <= float(max_tilt_deg)
        )

        clearance_pass: dict[str, bool] = {}
        tight_yaw_pass: dict[str, bool] = {}
        for tol_mm in swept_clearances_mm:
            key = f"{float(tol_mm):.1f}mm"
            in_xy = xy_error_mm <= float(tol_mm)
            clearance_pass[key] = physically_seated and in_xy and abs(signed_yaw_deg) <= float(yaw_tolerance_deg)
            tight_yaw_pass[key] = (
                physically_seated and in_xy and abs(signed_yaw_deg) <= float(tight_yaw_tolerance_deg)
            )

        return FixturePlacementMetrics(
            xy_error_mm=xy_error_mm,
            z_error_mm=z_error_mm,
            translation_error_mm=trans_err_m * 1000.0,
            signed_yaw_error_deg=signed_yaw_deg,
            tilt_error_deg=tilt_error_deg,
            total_orientation_error_deg=total_ori_deg,
            settled_speed_m_s=settled_speed,
            in_support_contact=support_contact,
            clearance_pass=clearance_pass,
            tight_yaw_clearance_pass=tight_yaw_pass,
            actual_in_fixture_xyz_m=(float(actual_xyz[0]), float(actual_xyz[1]), float(actual_xyz[2])),
        )
