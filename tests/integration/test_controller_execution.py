"""Integration tests for 3-joint physics-stepped controller motion and accuracy."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import (  # noqa: E402
    CollisionChecker,
    ForwardKinematics,
    RobotController,
    load_model,
    load_simulation_config,
)


class TestControllerExecution(unittest.TestCase):
    """Verify 3-joint trajectory execution, Cartesian accuracy, and collision abort."""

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
        self.checker = CollisionChecker.from_config(
            self.model, self.cfg.collision, kinematics=self.fk
        )

    def test_three_joint_trajectory_and_cartesian_accuracy(self) -> None:
        self.controller.set_configuration_deg([0.0, -30.0, 30.0])
        target_deg = [30.0, -15.0, 30.0]
        expected_xyz = self.fk.evaluate(np.radians(target_deg))

        result = self.controller.move_to_deg(
            target_deg,
            duration_s=1.5,
            collision_checker=self.checker,
            abort_on_collision=True,
        )
        self.assertTrue(result.success, msg=result.reason)
        self.assertFalse(result.aborted)
        self.assertLessEqual(result.max_error_rad, self.cfg.controller.position_tolerance_rad)

        ee_pos = self.controller.get_end_effector_position()
        np.testing.assert_allclose(ee_pos, expected_xyz, atol=0.005)
        self.assertGreater(ee_pos[1], 0.35)

    def test_move_aborts_when_collision_occurs_at_nonzero_yaw(self) -> None:
        self.controller.set_configuration_deg([20.0, 0.0, 0.0])
        result = self.controller.move_to_deg(
            [20.0, 0.0, 60.0],
            duration_s=1.0,
            collision_checker=self.checker,
            abort_on_collision=True,
        )
        self.assertFalse(result.success)
        self.assertTrue(result.aborted)
        self.assertIn("collision", result.reason.lower())


if __name__ == "__main__":
    unittest.main()
