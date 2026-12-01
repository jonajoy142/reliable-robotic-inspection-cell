"""Unit tests for 3-DOF joint-limit validation in RobotController."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import (  # noqa: E402
    ForwardKinematics,
    JointLimitError,
    RobotController,
    load_model,
    load_simulation_config,
)


class TestControllerLimits(unittest.TestCase):
    """Verify 3-joint limit validation and degree/radian interfaces."""

    def setUp(self) -> None:
        self.cfg = load_simulation_config()
        self.model, self.data = load_model(self.cfg.model.path)
        self.fk = ForwardKinematics(
            self.model,
            site_name=self.cfg.model.end_effector_site,
            joint_names=self.cfg.model.joints,
        )
        self.controller = RobotController(
            self.model,
            self.data,
            kinematics=self.fk,
            actuator_names=self.cfg.model.actuators,
            config=self.cfg.controller,
        )

    def test_valid_degree_and_radian_targets(self) -> None:
        ok, _ = self.controller.validate_joint_limits_rad([0.5, -0.5, 0.5])
        self.assertTrue(ok)
        applied = self.controller.set_target_deg([30.0, -15.0, 30.0])
        self.assertAlmostEqual(applied[0], math.radians(30.0), places=6)
        self.assertAlmostEqual(applied[1], math.radians(-15.0), places=6)
        self.assertAlmostEqual(applied[2], math.radians(30.0), places=6)

    def test_out_of_range_target_rejected_for_all_three_joints(self) -> None:
        with self.assertRaises(JointLimitError):
            self.controller.set_target_deg([190.0, 0.0, 0.0])  # base_yaw > 180 deg
        with self.assertRaises(JointLimitError):
            self.controller.set_target_deg([0.0, 100.0, 0.0])  # shoulder > 90 deg
        with self.assertRaises(JointLimitError):
            self.controller.set_target_deg([0.0, 0.0, -135.0])  # elbow < -120 deg
        with self.assertRaises(JointLimitError):
            self.controller.move_to_rad([0.0, 2.0, 0.0], duration_s=0.1)


if __name__ == "__main__":
    unittest.main()
