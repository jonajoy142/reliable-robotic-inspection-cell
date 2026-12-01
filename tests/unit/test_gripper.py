"""Unit tests for the parallel-jaw gripper model, limits, and symmetric motion."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import (  # noqa: E402
    GripperController,
    GripperLimitError,
    load_model,
    load_simulation_config,
)


class TestGripperController(unittest.TestCase):
    """Verify parallel-jaw gripper actuation, symmetry, and opening limits."""

    def setUp(self) -> None:
        self.cfg = load_simulation_config()
        self.model, self.data = load_model(self.cfg.model.path)
        self.gripper = GripperController(self.model, self.data, self.cfg.gripper)

    def test_opening_and_closing_limits_enforced(self) -> None:
        with self.assertRaises(GripperLimitError):
            self.gripper.set_target_width_m(-0.010)
        with self.assertRaises(GripperLimitError):
            self.gripper.set_target_width_m(0.120)
        with self.assertRaises(GripperLimitError):
            self.gripper.move_to_width_m(float("nan"))

    def test_open_close_and_symmetric_finger_motion(self) -> None:
        open_status = self.gripper.open(duration_s=0.4)
        self.assertTrue(open_status.success, msg=open_status.reason)
        self.assertAlmostEqual(
            open_status.actual_width_m, self.cfg.gripper.open_width_m, delta=0.002
        )
        self.assertAlmostEqual(
            open_status.left_finger_m, open_status.right_finger_m, delta=0.001
        )

        mid_status = self.gripper.move_to_width_m(0.040, duration_s=0.4)
        self.assertTrue(mid_status.success, msg=mid_status.reason)
        self.assertAlmostEqual(mid_status.actual_width_m, 0.040, delta=0.002)
        self.assertAlmostEqual(
            mid_status.left_finger_m, mid_status.right_finger_m, delta=0.001
        )

        close_status = self.gripper.close(duration_s=0.4)
        self.assertTrue(close_status.success, msg=close_status.reason)
        self.assertAlmostEqual(close_status.actual_width_m, 0.0, delta=0.002)
        self.assertAlmostEqual(
            close_status.left_finger_m, close_status.right_finger_m, delta=0.001
        )


if __name__ == "__main__":
    unittest.main()
