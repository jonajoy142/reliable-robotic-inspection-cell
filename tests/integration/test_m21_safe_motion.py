"""M21 on the MuJoCo 6-DOF cell: QP/CBF motion limits, compliant insertion, force/slip aborts."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_ROOT_DIR = Path(__file__).resolve().parents[2]
for _p in (_ROOT_DIR / "src", _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

from application import FixtureTaskCell  # noqa: E402
from manipulation.compliance import InsertionConfig  # noqa: E402
from manipulation.qp_controller import (  # noqa: E402
    QPControllerConfig,
    QPTaskController,
    SphereBarrier,
    workspace_box_barriers,
)
from task_execution.cell_ops import CellOps  # noqa: E402
from task_execution.fixture_tree import SAFE_STOP, SUCCESS, TreeConfig, run_fixture_mission  # noqa: E402


def _insert(cell, compliant, offset_mm, hook_factory=None, tree=None, **cfg):
    ops = CellOps(cell, insertion=InsertionConfig(compliant=compliant, **cfg), place_offset_mm=(0.0, offset_mm))
    if hook_factory:
        ops.insertion_hook = hook_factory(ops)
    outcome, bb, trace = run_fixture_mission(ops, tree)
    return ops, outcome, bb, trace


class TestQPOnArm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = FixtureTaskCell(arm_type="6dof")

    def _qp(self, barriers, **cfg):
        ok, _, why = self.cell._move_to_pose(np.array([0.46, 0.0, 0.45]), 0.0, 1.0, abort_on_collision=False)  # noqa: SLF001
        self.assertTrue(ok, why)
        c = QPControllerConfig(**cfg)
        return QPTaskController(self.cell.controller, barriers, c), c

    def test_reaches_free_target_within_limits(self):
        qp, c = self._qp(workspace_box_barriers((0.15, -0.35, 0.352), (0.70, 0.45, 0.60)), dq_max_rad_s=0.8)
        target = qp.tip() + np.array([0.0, -0.06, -0.05])
        res = qp.move_to(target, yaw_rad=0.0)
        self.assertTrue(res.success, res.reason)
        self.assertLessEqual(res.max_abs_dq, 0.8 + 1e-9)
        self.assertGreaterEqual(res.min_limit_margin_rad, 0.0)
        self.assertEqual(res.fallbacks, 0)

    def test_workspace_cbf_stops_at_floor(self):
        z_floor = 0.40
        qp, _ = self._qp(workspace_box_barriers((0.15, -0.35, z_floor), (0.70, 0.45, 0.60)), timeout_s=3.0)
        start = qp.tip()
        res = qp.move_to([start[0], start[1], z_floor - 0.08], yaw_rad=0.0)  # target below the floor
        self.assertFalse(res.success)
        self.assertIn("CBF", res.reason)
        self.assertGreaterEqual(res.min_h, -1e-9)  # commanded state never leaves the safe set
        self.assertGreaterEqual(res.min_h_actual, -4e-3)  # measured tip: bounded by actuator tracking error

    def test_obstacle_cbf_keeps_tool_outside_keepout(self):
        qp0, _ = self._qp([])
        start = qp0.tip()
        goal = start + np.array([0.0, -0.12, 0.0])
        mid = (start + goal) / 2.0
        obs = SphereBarrier(tuple(mid), 0.03)
        qp, _ = self._qp(workspace_box_barriers((0.15, -0.35, 0.352), (0.70, 0.45, 0.60)) + [obs], timeout_s=3.0)
        res = qp.move_to(goal, yaw_rad=0.0)
        self.assertGreaterEqual(res.min_h, -1e-9)
        self.assertGreaterEqual(res.min_h_actual, -4e-3)
        self.assertIn("sphere", res.active_cbf)  # barrier was active, not vacuous


class TestCompliantInsertion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = FixtureTaskCell(arm_type="6dof")

    def test_aligned_insertion_succeeds_with_no_contact_force(self):
        ops, outcome, bb, _ = _insert(self.cell, True, 0.0)
        self.assertEqual(outcome, SUCCESS, bb.get("fail_reason"))
        self.assertLess(ops.insertion.peak_force_n, 1.0)
        self.assertLessEqual(ops.metrics.xy_error_mm, 1.0)

    def test_lateral_misalignment_complies_with_lower_force_than_stiff(self):
        # Exactly 6 mm seats on macOS and Linux, but this is one deterministic point, not a robust region: nearby offsets
        # can jam (see docs/BENCHMARKS.md section 4 and experiments/run_m21_insertion_robustness.py).
        ops_s, out_s, _, _ = _insert(self.cell, False, 6.0)
        ops_c, out_c, bb, _ = _insert(self.cell, True, 6.0)
        self.assertEqual(out_c, SUCCESS, bb.get("fail_reason"))
        self.assertTrue(ops_c.insertion.success)
        self.assertLess(ops_c.insertion.peak_force_n, 0.75 * ops_s.insertion.peak_force_n)
        self.assertLess(ops_c.insertion.peak_lateral_n, ops_s.insertion.peak_lateral_n)
        self.assertLessEqual(ops_c.metrics.xy_error_mm, 5.0)

    def test_jammed_contact_force_aborts_to_safe_stop(self):
        ops, outcome, bb, trace = _insert(self.cell, True, 8.0, f_abort_n=3.0)  # jammed on a rail: force limit trips
        self.assertEqual(outcome, SAFE_STOP)
        self.assertEqual(ops.insertion.kind, "force")
        self.assertTrue(bb.get("fail_reason").startswith("Jam"))
        self.assertEqual(bb.get("fault"), "jam")
        self.assertLess(ops.insertion.peak_force_n, 8.0)  # aborted promptly, no runaway force
        self.assertNotIn(("Verify", "SUCCESS"), trace)
        self.assertNotIn(("Verify", "FAILURE"), trace)

    def test_unreachable_pocket_aborts_after_bounded_search(self):
        ops, outcome, bb, _ = _insert(self.cell, True, -12.0)
        self.assertEqual(outcome, SAFE_STOP)
        self.assertIn(ops.insertion.kind, ("jam", "force"))
        self.assertTrue(bb.get("fail_reason").startswith("Jam"))

    def test_in_hand_slip_aborts_cleanly(self):
        cell = self.cell

        def hook_factory(ops):
            state = {"done": False}

            def hook(t):
                if t > 0.1 and not state["done"]:
                    state["done"] = True
                    cell.data.qpos[cell._bracket_qadr] += 0.004  # noqa: SLF001  4 mm slip along the free (non-jaw) axis

            return hook

        tree = TreeConfig(max_place_retries=0)
        ops, outcome, bb, trace = _insert(cell, True, 0.0, hook_factory, tree)
        self.assertEqual(outcome, SAFE_STOP)
        self.assertEqual(ops.insertion.kind, "slip")
        self.assertEqual(bb.get("fault"), "slip")
        self.assertTrue(bb.get("fail_reason").startswith("Slip"))
        self.assertNotIn(("Verify", "SUCCESS"), trace)


if __name__ == "__main__":
    unittest.main()
