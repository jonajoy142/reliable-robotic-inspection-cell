"""Integration tests for M13 camera-only RGB-D localisation and 6-DOF fixture placement."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

_ROOT_DIR = Path(__file__).resolve().parents[2]
_SRC_DIR = _ROOT_DIR / "src"
for _p in (_SRC_DIR, _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from application import FixtureTaskCell  # noqa: E402
from perception import InspectionFrameTree  # noqa: E402


class M13FixturePositioningIntegrationTests(unittest.TestCase):
    """Verify end-to-end camera-only perception and 6-DOF fixture placement."""

    def test_camera_only_bracket_and_marker_localisation_across_yaws(self) -> None:
        cell = FixtureTaskCell(arm_type="6dof")
        test_cases = [
            ((0.46, -0.10), 0.0),
            ((0.43, -0.05), 75.0),
            ((0.50, -0.12), -110.0),
        ]
        for (bx, by), yaw_deg in test_cases:
            cell.reset_scene(bracket_xy_m=(bx, by), bracket_yaw_deg=yaw_deg)
            cell.controller.set_configuration_rad(cell._observe_q)
            frame = cell.camera.capture_rgbd(cell.data, include_segmentation=False)

            self.assertIsNone(frame.segmentation)
            b_est = cell.localiser.estimate_bracket_pose(frame)
            m_est = cell.localiser.estimate_marker_pose(frame)

            self.assertTrue(b_est.found, f"Bracket not detected: {b_est.reason}")
            self.assertTrue(b_est.datum_detected, "Datum dot not detected")
            self.assertIsNotNone(b_est.position_world_m)
            self.assertIsNotNone(b_est.yaw_rad)

            xy_err_mm = float(np.linalg.norm(b_est.position_world_m[:2] - np.array([bx, by])) * 1000.0)
            dyaw_deg = ((math.degrees(b_est.yaw_rad) - yaw_deg + 180.0) % 360.0) - 180.0
            self.assertLessEqual(xy_err_mm, 5.0, f"Bracket XY err {xy_err_mm:.2f} mm at yaw={yaw_deg}")
            self.assertLessEqual(abs(dyaw_deg), 5.0, f"Bracket yaw err {dyaw_deg:.2f} deg at yaw={yaw_deg}")

            self.assertTrue(m_est.found, f"Marker not detected: {m_est.reason}")
            self.assertIsNotNone(m_est.T_camera_marker)
            tree = InspectionFrameTree.from_mujoco(cell.model, cell.data)
            T_base_fix_est = tree.fixture_from_camera_marker(m_est.T_camera_marker)
            T_world_fix_est = tree.T_world_base @ T_base_fix_est
            fix_xy_err_mm = float(
                np.linalg.norm(T_world_fix_est.translation_m[:2] - np.array([0.48, 0.24])) * 1000.0
            )
            self.assertLessEqual(fix_xy_err_mm, 6.0)

    def test_6dof_places_rotated_bracket_into_fixture(self) -> None:
        cell_6dof = FixtureTaskCell(arm_type="6dof")
        res = cell_6dof.run_trial(
            bracket_xy_m=(0.45, -0.08),
            bracket_yaw_deg=75.0,
            fixture_yaw_deg=0.0,
            condition="randomised_yaw",
            seed=7,
        )
        self.assertTrue(res.executed, f"6-DOF execution aborted: {res.abort_reason}")
        self.assertIsNotNone(res.placement)
        assert res.placement is not None
        self.assertTrue(
            res.placement.clearance_pass["5.0mm"],
            f"6-DOF missed 5.0mm fixture pocket: xy={res.placement.xy_error_mm:.2f}mm, "
            f"yaw={res.placement.signed_yaw_error_deg:.2f}deg, tilt={res.placement.tilt_error_deg:.2f}deg",
        )
        self.assertLessEqual(abs(res.placement.signed_yaw_error_deg), 5.0)

    def test_3dof_fails_rotated_bracket_where_6dof_succeeds(self) -> None:
        cell_3dof = FixtureTaskCell(arm_type="3dof")
        res3 = cell_3dof.run_trial(
            bracket_xy_m=(0.45, -0.08),
            bracket_yaw_deg=75.0,
            fixture_yaw_deg=0.0,
            condition="randomised_yaw",
            seed=7,
        )
        self.assertIsNotNone(res3.placement)
        assert res3.placement is not None
        self.assertFalse(res3.placement.clearance_pass["5.0mm"])


if __name__ == "__main__":
    unittest.main()
