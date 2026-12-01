"""Unit tests for 3-DOF MuJoCo and geometric collision detection across yaw angles."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import (  # noqa: E402
    CollisionChecker,
    ForwardKinematics,
    load_model,
    load_simulation_config,
)


class TestCollisionChecker(unittest.TestCase):
    """Verify collision detection at zero, positive, and negative base yaw angles."""

    def setUp(self) -> None:
        self.cfg = load_simulation_config()
        self.model, _ = load_model(self.cfg.model.path)
        self.fk = ForwardKinematics(
            self.model,
            site_name=self.cfg.model.end_effector_site,
            joint_names=self.cfg.model.joints,
        )
        self.checker = CollisionChecker.from_config(
            self.model, self.cfg.collision, kinematics=self.fk
        )

    def test_safe_configurations_across_yaw_angles(self) -> None:
        for yaw_deg in (-45.0, 0.0, 45.0, 135.0):
            report = self.checker.check_configuration(
                [math.radians(yaw_deg), math.radians(-15.0), math.radians(30.0)]
            )
            self.assertTrue(report.is_collision_free, msg=f"yaw={yaw_deg}: {report.summary}")
            self.assertFalse(report.has_robot_table_collision)
            self.assertFalse(report.has_self_collision)

    def test_table_contact_detected_at_nonzero_yaw(self) -> None:
        for yaw_deg in (-25.0, 0.0, 25.0):
            report = self.checker.check_configuration(
                [math.radians(yaw_deg), 0.0, math.radians(30.0)]
            )
            self.assertFalse(report.is_collision_free, msg=f"yaw={yaw_deg}")
            self.assertTrue(report.has_robot_table_collision)
            pairs = {(p.geom1, p.geom2) for p in report.robot_table_collisions}
            self.assertTrue(
                any(
                    (
                        "forearm_link" in pair
                        or "left_finger_pad" in pair
                        or "right_finger_pad" in pair
                    )
                    and "table_top" in pair
                    for pair in pairs
                )
            )

    def test_thin_table_piercing_detected_at_nonzero_yaw(self) -> None:
        for yaw_deg in (-30.0, 0.0, 30.0):
            report = self.checker.check_configuration(
                [math.radians(yaw_deg), 0.0, math.radians(90.0)]
            )
            self.assertFalse(report.is_collision_free, msg=f"yaw={yaw_deg}")
            self.assertTrue(report.has_robot_table_collision)

    def test_pointing_away_from_table_is_collision_free(self) -> None:
        # At yaw = 180 deg, arm points along -X away from the table even when lowered
        report = self.checker.check_configuration(
            [math.radians(180.0), 0.0, math.radians(60.0)]
        )
        self.assertTrue(report.is_collision_free, msg=report.summary)

    def test_base_self_collision_detected(self) -> None:
        for yaw_deg in (0.0, 45.0):
            report = self.checker.check_configuration(
                [math.radians(yaw_deg), math.radians(90.0), 0.0]
            )
            self.assertFalse(report.is_collision_free)
            self.assertTrue(report.has_self_collision)


if __name__ == "__main__":
    unittest.main()
