"""Unit tests for 3-DOF forward kinematics and 3D DLS inverse kinematics."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import (  # noqa: E402
    ForwardKinematics,
    InverseKinematicsSolver,
    load_model,
    load_simulation_config,
)


class TestKinematics(unittest.TestCase):
    """Validate 3-DOF FK yaw behaviour and 3D DLS IK convergence/rejection."""

    def setUp(self) -> None:
        self.cfg = load_simulation_config()
        self.model, _ = load_model(self.cfg.model.path)
        self.fk = ForwardKinematics(
            self.model,
            site_name=self.cfg.model.end_effector_site,
            joint_names=self.cfg.model.joints,
        )
        self.ik = InverseKinematicsSolver.from_config(self.fk, self.cfg.ik)
        self.base_xy = self.fk.get_joint_world_anchor(0)[:2]

    def test_forward_kinematics_zero_yaw(self) -> None:
        pos_zero = self.fk.evaluate([0.0, 0.0, 0.0])
        np.testing.assert_allclose(pos_zero, [0.75, 0.0, 0.54], atol=1e-4)

        pos_bent = self.fk.evaluate(
            [0.0, math.radians(-15.0), math.radians(30.0)]
        )
        np.testing.assert_allclose(pos_bent, [0.721037, 0.0, 0.552941], atol=1e-4)

    def test_forward_kinematics_positive_and_negative_yaw_preserve_reach(self) -> None:
        shoulder = math.radians(-15.0)
        elbow = math.radians(30.0)
        pos_zero = self.fk.evaluate([0.0, shoulder, elbow])
        pos_pos_yaw = self.fk.evaluate([math.radians(30.0), shoulder, elbow])
        pos_neg_yaw = self.fk.evaluate([math.radians(-30.0), shoulder, elbow])

        r_zero = math.hypot(pos_zero[0] - self.base_xy[0], pos_zero[1] - self.base_xy[1])
        r_pos = math.hypot(pos_pos_yaw[0] - self.base_xy[0], pos_pos_yaw[1] - self.base_xy[1])
        r_neg = math.hypot(pos_neg_yaw[0] - self.base_xy[0], pos_neg_yaw[1] - self.base_xy[1])

        self.assertAlmostEqual(r_pos, r_zero, places=5)
        self.assertAlmostEqual(r_neg, r_zero, places=5)
        self.assertAlmostEqual(pos_pos_yaw[2], pos_zero[2], places=5)
        self.assertAlmostEqual(pos_neg_yaw[2], pos_zero[2], places=5)
        self.assertGreater(pos_pos_yaw[1], 0.35)
        self.assertAlmostEqual(pos_neg_yaw[1], -pos_pos_yaw[1], places=5)
        self.assertAlmostEqual(pos_pos_yaw[0], pos_neg_yaw[0], places=5)

    def test_ik_converges_for_nonzero_y_targets(self) -> None:
        seed = np.radians([0.0, -30.0, 30.0])
        for target in ([0.55, 0.30, 0.55], [0.55, -0.30, 0.55], [0.45, 0.25, 0.70]):
            target_arr = np.asarray(target, dtype=float)
            result = self.ik.solve(target_arr, initial_angles_rad=seed)
            self.assertTrue(result.converged, msg=f"{target}: {result.reason}")
            self.assertLessEqual(result.position_error_m, self.cfg.ik.tolerance_m)
            ok, _ = self.fk.joint_limits.check(result.joint_angles_rad)
            self.assertTrue(ok)
            fk_check = self.fk.evaluate(result.joint_angles_rad)
            np.testing.assert_allclose(fk_check, target_arr, atol=self.cfg.ik.tolerance_m)

    def test_ik_zero_y_regression(self) -> None:
        target = np.array([0.721, 0.0, 0.553])
        result = self.ik.solve(
            target, initial_angles_rad=np.radians([0.0, -30.0, 30.0])
        )
        self.assertTrue(result.converged, msg=result.reason)
        self.assertLessEqual(result.position_error_m, self.cfg.ik.tolerance_m)
        self.assertAlmostEqual(float(result.joint_angles_rad[0]), 0.0, places=3)
        np.testing.assert_allclose(result.achieved_position, target, atol=self.cfg.ik.tolerance_m)

    def test_ik_handles_singular_initial_configurations(self) -> None:
        # 1) Fully extended [0, 0, 0] seed reaching inward + lateral target
        result_inward = self.ik.solve([0.45, 0.20, 0.54], initial_angles_rad=[0.0, 0.0, 0.0])
        self.assertTrue(result_inward.converged, msg=result_inward.reason)
        self.assertLessEqual(result_inward.position_error_m, self.cfg.ik.tolerance_m)

        # 2) Overhead yaw-axis target (-0.10, 0.0, 0.99) where base yaw axis passes through tip
        result_overhead = self.ik.solve([-0.10, 0.0, 0.99], initial_angles_rad=[0.5, -0.5, 0.5])
        self.assertTrue(result_overhead.converged, msg=result_overhead.reason)
        self.assertLessEqual(result_overhead.position_error_m, self.cfg.ik.tolerance_m)

    def test_ik_rejects_unreachable_targets(self) -> None:
        for unreachable in ([1.25, 0.0, 0.54], [0.55, 1.10, 0.60], [-0.10, 0.0, 1.60]):
            result = self.ik.solve(unreachable)
            self.assertFalse(result.converged)
            self.assertGreater(result.position_error_m, self.cfg.ik.tolerance_m)
            self.assertTrue(len(result.reason) > 0)


if __name__ == "__main__":
    unittest.main()
