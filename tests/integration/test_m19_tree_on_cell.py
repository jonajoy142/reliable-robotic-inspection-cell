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
from task_execution.fixture_tree import SAFE_STOP, SUCCESS, run_fixture_mission  # noqa: E402


class TestTreeOnCell(unittest.TestCase):
    def test_nominal_placement_succeeds_within_1mm(self):
        ops = CellOps(FixtureTaskCell(arm_type="6dof"))
        outcome, bb, _ = run_fixture_mission(ops)
        self.assertEqual(outcome, SUCCESS, bb.get("fail_reason"))
        self.assertLessEqual(ops.metrics.xy_error_mm, 1.0)


class TestM20CovarianceOnCell(unittest.TestCase):
    """Live sigma / marker residual drive the Gate (M20)."""

    @classmethod
    def setUpClass(cls):
        cls.cell = FixtureTaskCell(arm_type="6dof")

    def test_nominal_exposes_small_sigma_and_marker_residual(self):
        ops = CellOps(self.cell)
        ops.observe()
        obs = ops.localise()
        self.assertTrue(obs.found)
        self.assertLess(obs.sigma_mm, ops.clearance_budget_mm)
        self.assertLess(obs.marker_residual_mm, 1.0)

    def test_repeated_observation_shrinks_sigma(self):
        ops = CellOps(self.cell, noise_mm=0.7, seed=1)
        ops.observe()
        sig = [ops.localise().sigma_mm for _ in range(3)]
        self.assertGreater(sig[0], sig[1])
        self.assertGreater(sig[1], sig[2])
        self.assertAlmostEqual(sig[2] / sig[0], 1.0 / 3.0**0.5, delta=0.05)

    def test_noise_triggers_reobserve_then_places(self):
        ops = CellOps(self.cell, noise_mm=0.7, seed=1)
        outcome, bb, trace = run_fixture_mission(ops, ops.tree_config())
        self.assertEqual(outcome, SUCCESS, bb.get("fail_reason"))
        self.assertGreaterEqual(ops._filter.n, 2)  # noqa: SLF001
        self.assertIn(("Gate", "FAILURE"), trace)  # first gate rejected on sigma
        self.assertLessEqual(ops.metrics.xy_error_mm, 2.5)

    def test_extreme_noise_aborts_to_safe_stop_without_grasp(self):
        ops = CellOps(self.cell, noise_mm=10.0, seed=2)
        outcome, bb, trace = run_fixture_mission(ops, ops.tree_config())
        self.assertEqual(outcome, SAFE_STOP)
        self.assertNotIn(("Grasp", "SUCCESS"), trace)
        self.assertNotIn(("Grasp", "FAILURE"), trace)
        self.assertEqual(bb.get("reobserve_attempts"), 3)

    def test_persistent_marker_drift_recalibrates_once_then_stops(self):
        ops = CellOps(self.cell, marker_offset_mm=3.0)
        outcome, bb, trace = run_fixture_mission(ops, ops.tree_config())
        self.assertEqual(outcome, SAFE_STOP)
        self.assertEqual(bb.get("recalibrations"), 1)
        self.assertNotIn(("Grasp", "SUCCESS"), trace)


if __name__ == "__main__":
    unittest.main()
