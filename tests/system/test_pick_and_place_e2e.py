"""System-level end-to-end tests for Milestone 5 pick-and-place and failure detection."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_ROOT_DIR = Path(__file__).resolve().parents[2]
_SRC_DIR = _ROOT_DIR / "src"
_SCRIPTS_DIR = _ROOT_DIR / "scripts"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fault_injection_demo import run_fault_scenario  # noqa: E402
from gripper_demo import run_gripper_demo  # noqa: E402
from manipulation import FaultType, PlacementOutcome  # noqa: E402
from pick_and_place_demo import run_pick_and_place  # noqa: E402


class TestPickAndPlaceSystem(unittest.TestCase):
    """End-to-end tests for gripper, nominal pick-and-place, and wrong placement."""

    def test_headless_gripper_demo_succeeds(self) -> None:
        self.assertTrue(run_gripper_demo(headless=True))

    def test_end_to_end_pick_and_place_small_block(self) -> None:
        res = run_pick_and_place(
            object_name="part_small_block",
            destination_xy=(0.48, -0.15),
            headless=True,
        )
        self.assertTrue(res.success, msg=res.reason)
        assert res.placement_verification is not None
        self.assertEqual(
            res.placement_verification.outcome, PlacementOutcome.PLACEMENT_SUCCESS
        )
        self.assertLess(res.placement_verification.xy_error_m, 0.015)

    def test_wrong_destination_detected_as_placement_failed(self) -> None:
        res = run_fault_scenario(FaultType.WRONG_DESTINATION, headless=True)
        self.assertFalse(res.success)
        self.assertEqual(res.failure_stage, "PLACEMENT_VERIFICATION")
        assert res.placement_verification is not None
        self.assertEqual(
            res.placement_verification.outcome, PlacementOutcome.PLACEMENT_FAILED
        )


if __name__ == "__main__":
    unittest.main()
