"""M19: behavior tree drives the real 6-DOF fixture cell through a nominal placement."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_ROOT_DIR = Path(__file__).resolve().parents[2]
for _p in (_ROOT_DIR / "src", _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from application import FixtureTaskCell  # noqa: E402
from task_execution.cell_ops import CellOps  # noqa: E402
from task_execution.fixture_tree import SUCCESS, run_fixture_mission  # noqa: E402


class TestTreeOnCell(unittest.TestCase):
    def test_nominal_placement_succeeds_within_1mm(self):
        ops = CellOps(FixtureTaskCell(arm_type="6dof"))
        outcome, bb, _ = run_fixture_mission(ops)
        self.assertEqual(outcome, SUCCESS, bb.get("fail_reason"))
        self.assertLessEqual(ops.metrics.xy_error_mm, 1.0)


if __name__ == "__main__":
    unittest.main()
