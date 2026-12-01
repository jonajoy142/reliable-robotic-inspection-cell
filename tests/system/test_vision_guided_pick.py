"""System-level end-to-end tests for Milestone 6 vision-guided manipulation."""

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

from manipulation import PlacementOutcome  # noqa: E402
from perception import LocalisationStatus  # noqa: E402
from vision_guided_pick_demo import run_vision_guided_pick  # noqa: E402


class TestVisionGuidedPickSystem(unittest.TestCase):
    """End-to-end verification from simulated RGB-D perception to physical pick-and-place."""

    def test_vision_guided_pick_and_place_small_block(self) -> None:
        res = run_vision_guided_pick(
            object_name="part_small_block",
            destination_xy=(0.48, -0.15),
            headless=True,
        )
        self.assertTrue(res.success, msg=res.reason)
        self.assertEqual(res.localisation.status, LocalisationStatus.VALID)
        assert res.localisation.localisation_error_m is not None
        self.assertLess(res.localisation.localisation_error_m, 0.015)

        assert res.pick_place is not None
        assert res.pick_place.placement_verification is not None
        self.assertEqual(
            res.pick_place.placement_verification.outcome,
            PlacementOutcome.PLACEMENT_SUCCESS,
        )
        self.assertLess(res.pick_place.placement_verification.xy_error_m, 0.015)

    def test_rejects_target_when_error_threshold_exceeded(self) -> None:
        res = run_vision_guided_pick(
            object_name="part_block",
            destination_xy=(0.48, -0.15),
            headless=True,
            max_localisation_error_m=1e-6,
        )
        self.assertFalse(res.success)
        self.assertIsNone(res.pick_place)
        self.assertIn("exceeds threshold", res.reason)


if __name__ == "__main__":
    unittest.main()
