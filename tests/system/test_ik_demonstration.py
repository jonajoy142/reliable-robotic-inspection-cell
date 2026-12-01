"""System-level end-to-end test of the Milestone 4 3-DOF IK demonstration."""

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

from demonstrate_ik import run_demonstration  # noqa: E402


class TestIKDemonstrationSystem(unittest.TestCase):
    """Run the headless end-to-end 3D IK demonstration workflow."""

    def test_headless_3d_demonstration_and_zero_y_regression(self) -> None:
        succeeded = run_demonstration(
            target_xyz=(0.550, 0.300, 0.550),
            regression_target_xyz=(0.721, 0.000, 0.553),
            headless=True,
        )
        self.assertTrue(succeeded)


if __name__ == "__main__":
    unittest.main()
