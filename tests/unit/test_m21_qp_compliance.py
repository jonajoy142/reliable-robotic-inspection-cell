"""M21 unit tests: QP limits, CBF rows, impedance law, wrench/slip sensing, BT slip/jam recovery."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_ROOT_DIR = Path(__file__).resolve().parents[2]
for _p in (_ROOT_DIR / "src", _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from manipulation.compliance import ContactWrenchMonitor, ImpedanceLaw, SlipMonitor  # noqa: E402
from manipulation.qp_controller import (  # noqa: E402
    HalfSpaceBarrier,
    SphereBarrier,
    cbf_rows,
    joint_step_bounds,
    solve_velocity_qp,
    workspace_box_barriers,
)
from task_execution.fixture_tree import SAFE_STOP, SUCCESS, Observation, TreeConfig, run_fixture_mission  # noqa: E402
from tests.unit.test_m19_behavior_tree import FakeOps  # noqa: E402

DT = 0.01
LO, HI = np.full(3, -1.0), np.full(3, 1.0)
J = np.array([[1.0, 0.2, 0.0], [0.0, 1.0, 0.3], [0.1, 0.0, 1.0]])


class TestQP(unittest.TestCase):
    def test_velocity_limit_enforced(self):
        sol = solve_velocity_qp(J, [50.0, -50.0, 50.0], np.zeros(3), LO, HI, np.full(3, 0.5), DT)
        self.assertTrue(np.all(np.abs(sol.dq) <= 0.5 + 1e-9))

    def test_position_limit_enforced(self):
        q = np.array([0.999, 0.0, -0.999])
        sol = solve_velocity_qp(np.eye(3), [5.0, 0.0, -5.0], q, LO, HI, np.full(3, 5.0), DT)
        self.assertLessEqual(q[0] + sol.dq[0] * DT, 1.0 + 1e-9)
        self.assertGreaterEqual(q[2] + sol.dq[2] * DT, -1.0 - 1e-9)

    def test_unconstrained_tracks_reachable_twist(self):
        v = np.array([0.1, -0.05, 0.02])
        sol = solve_velocity_qp(J, v, np.zeros(3), LO, HI, np.full(3, 5.0), DT, damping=1e-9)
        np.testing.assert_allclose(J @ sol.dq, v, atol=1e-4)

    def test_bounds_recover_from_outside_limit(self):
        lo, hi = joint_step_bounds([1.2], [-1.0], [1.0], [0.5], DT)
        self.assertLessEqual(hi[0], 0.0)
        self.assertLessEqual(lo[0], hi[0])

    def test_halfspace_cbf_inequality(self):
        p = np.array([0.0, 0.0, 0.004])  # 4 mm above the plane z = 0
        bar = HalfSpaceBarrier((0, 0, 1), 0.0)
        A, b, hv = cbf_rows(p, J, [bar], alpha=10.0)
        sol = solve_velocity_qp(J, [0, 0, -1.0], np.zeros(3), LO, HI, np.full(3, 50.0), DT, A_ineq=A, b_ineq=b)
        h_dot = float(bar.grad(p) @ J @ sol.dq)
        self.assertGreaterEqual(h_dot + 10.0 * hv[0], -1e-7)  # h_dot + alpha h >= 0
        self.assertGreaterEqual(h_dot, -10.0 * 0.004 - 1e-7)

    def test_sphere_cbf_blocks_approach_and_allows_retreat(self):
        bar = SphereBarrier((0.0, 0.0, 0.0), 0.1)
        p = np.array([0.101, 0.0, 0.0])
        A, b, _ = cbf_rows(p, np.eye(3), [bar], alpha=5.0)
        into = solve_velocity_qp(np.eye(3), [-1.0, 0, 0], np.zeros(3), LO, HI, np.full(3, 5.0), DT, A_ineq=A, b_ineq=b)
        self.assertGreaterEqual(into.dq[0], -5.0 * 0.001 - 1e-7)
        away = solve_velocity_qp(np.eye(3), [1.0, 0, 0], np.zeros(3), LO, HI, np.full(3, 5.0), DT, A_ineq=A, b_ineq=b)
        self.assertGreater(away.dq[0], 0.9)

    def test_workspace_box_has_six_faces_and_is_positive_inside(self):
        bars = workspace_box_barriers([0, 0, 0], [1, 1, 1])
        self.assertEqual(len(bars), 6)
        self.assertTrue(all(b.h(np.array([0.5, 0.5, 0.5])) > 0 for b in bars))
        self.assertLess(min(b.h(np.array([0.5, 0.5, 1.2])) for b in bars), 0)

    def test_infeasible_constraints_fall_back_to_stop(self):
        A, b = np.array([[1.0, 0, 0], [-1.0, 0, 0]]), np.array([1.0, 1.0])  # dq0>=1 and dq0<=-1
        sol = solve_velocity_qp(J, [1, 0, 0], np.zeros(3), LO, HI, np.full(3, 5.0), DT, A_ineq=A, b_ineq=b)
        self.assertTrue(sol.fallback)
        np.testing.assert_allclose(sol.dq, 0.0, atol=1e-12)


class TestImpedance(unittest.TestCase):
    def test_spring_damper_converges_to_f_over_k(self):
        law = ImpedanceLaw(0.5, 60.0, 200.0)
        for _ in range(2000):
            law.step(2.0, 0.002)
        self.assertAlmostEqual(law.x, 2.0 / 200.0, places=5)

    def test_pure_damper_regulates_force_rate(self):
        law = ImpedanceLaw(0.5, 100.0, 0.0)
        for _ in range(1000):
            law.step(2.0, 0.002)
        self.assertAlmostEqual(law.v, 2.0 / 100.0, places=4)

    def test_offset_clamped(self):
        law = ImpedanceLaw(0.5, 10.0, 0.0, limit=0.003)
        for _ in range(2000):
            law.step(5.0, 0.002)
        self.assertLessEqual(abs(law.x), 0.003 + 1e-12)


_XML = """
<mujoco><option timestep="0.002"/>
 <worldbody>
  <geom name="floor" type="box" size="0.2 0.2 0.01" pos="0 0 -0.01"/>
  <site name="tool" pos="0 0 0.5"/>
  <body name="part" pos="0 0 0.02"><freejoint/><geom name="pg" type="box" size="0.02 0.02 0.02" mass="0.1"/></body>
 </worldbody></mujoco>"""


class TestSensing(unittest.TestCase):
    def setUp(self):
        self.m = mujoco.MjModel.from_xml_string(_XML)
        self.d = mujoco.MjData(self.m)

    def test_wrench_supports_weight_upward(self):
        for _ in range(500):
            mujoco.mj_step(self.m, self.d)
        w = ContactWrenchMonitor(self.m, self.d, "part", ["floor"]).read()
        self.assertGreater(w.n_contacts, 0)
        self.assertAlmostEqual(w.fz, 0.1 * 9.81, delta=0.05)
        self.assertLess(w.lateral, 0.05)

    def test_wrench_ignores_unlisted_geoms(self):
        for _ in range(500):
            mujoco.mj_step(self.m, self.d)
        self.m.geom("floor")  # exists, but not monitored
        self.assertEqual(ContactWrenchMonitor(self.m, self.d, "part", ["pg"]).read().n_contacts, 0)

    def test_slip_residual_translation_and_rotation(self):
        mujoco.mj_forward(self.m, self.d)
        s = SlipMonitor(self.m, self.d, "tool", "part")
        s.lock()
        self.assertEqual(s.residual(), (0.0, 0.0))
        self.d.qpos[0] += 0.003
        mujoco.mj_forward(self.m, self.d)
        self.assertAlmostEqual(s.residual()[0], 3.0, places=6)
        self.d.qpos[3:7] = [np.cos(np.radians(5) / 2), 0, 0, np.sin(np.radians(5) / 2)]
        mujoco.mj_forward(self.m, self.d)
        self.assertAlmostEqual(s.residual()[1], 5.0, places=3)


class TestTreeContactFaults(unittest.TestCase):
    def test_slip_then_replace_succeeds(self):
        ops = FakeOps(place=[(False, "Slip: part moved 3.00 mm in hand"), (True, "")])
        outcome, bb, trace = run_fixture_mission(ops, TreeConfig())
        self.assertEqual(outcome, SUCCESS)
        self.assertEqual(ops.calls.count("place"), 2)
        self.assertEqual(ops.calls.count("grasp"), 2)
        self.assertEqual(bb.get("place_retries"), 1)

    def test_persistent_slip_safe_stops(self):
        ops = FakeOps(place=[(False, "Slip: part moved 3.00 mm in hand")])
        outcome, bb, _ = run_fixture_mission(ops, TreeConfig())
        self.assertEqual(outcome, SAFE_STOP)
        self.assertEqual(ops.calls.count("place"), 2)  # bounded: one retry only
        self.assertIn("safe_halt", ops.calls)
        self.assertNotIn("verify", ops.calls)

    def test_jam_safe_stops_without_retry(self):
        ops = FakeOps(place=[(False, "Jam: contact force 13.0 N exceeds limit")])
        outcome, bb, _ = run_fixture_mission(ops, TreeConfig())
        self.assertEqual(outcome, SAFE_STOP)
        self.assertEqual(bb.get("fault"), "jam")
        self.assertEqual(ops.calls.count("place"), 1)
        self.assertNotIn("verify", ops.calls)
        self.assertIn("safe_halt", ops.calls)


if __name__ == "__main__":
    unittest.main()
