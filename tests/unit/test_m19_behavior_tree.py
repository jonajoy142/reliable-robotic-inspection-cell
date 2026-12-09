"""M19 behavior-tree core: nominal execution and every injected-failure recovery."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_ROOT_DIR = Path(__file__).resolve().parents[2]
for _p in (_ROOT_DIR / "src", _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from task_execution.blackboard import Blackboard  # noqa: E402
from task_execution.bt import Action, AsyncAction, Sequence, Status, run_tree  # noqa: E402
from task_execution.fixture_tree import (  # noqa: E402
    SAFE_STOP,
    SUCCESS,
    Observation,
    TreeConfig,
    run_fixture_mission,
)


class FakeOps:
    """Scripted ops; each list is consumed per call, last value repeats."""

    def __init__(self, obs=None, grasp=None, transit=None, place=None, verify=None, recal=True):
        self.obs = list(obs or [Observation(True, 0.1, 0.1)])
        self.script = {
            "grasp": list(grasp or [(True, "")]),
            "transit": list(transit or [(True, "")]),
            "place": list(place or [(True, "")]),
            "verify": list(verify or [(True, "")]),
        }
        self.recal = recal
        self.calls: list[str] = []

    def _next(self, seq):
        return seq.pop(0) if len(seq) > 1 else seq[0]

    def observe(self): self.calls.append("observe")
    def localise(self): self.calls.append("localise"); return self._next(self.obs)
    def grasp(self): self.calls.append("grasp"); return self._next(self.script["grasp"])
    def transit(self): self.calls.append("transit"); return self._next(self.script["transit"])
    def place(self): self.calls.append("place"); return self._next(self.script["place"])
    def verify(self): self.calls.append("verify"); return self._next(self.script["verify"])
    def release_and_retreat(self): self.calls.append("release")
    def recalibrate(self): self.calls.append("recalibrate"); return self.recal
    def safe_halt(self): self.calls.append("safe_halt")


GOOD = Observation(True, 0.1, 0.1)


class TestEngine(unittest.TestCase):
    def test_sequence_and_blackboard(self):
        bb = Blackboard()
        tree = Sequence("s", [Action("a", lambda b: (b.set("x", 1), Status.SUCCESS)[1]),
                              Action("b", lambda b: Status.SUCCESS if b.get("x") == 1 else Status.FAILURE)])
        st, trace = run_tree(tree, bb)
        self.assertIs(st, Status.SUCCESS)
        self.assertEqual(bb.log, [("x", 1)])

    def test_async_action_runs_over_ticks(self):
        def gen(bb):
            yield None
            yield None
            return Status.SUCCESS
        n = {"ticks": 0}
        node = AsyncAction("async", gen)
        bb = Blackboard()
        while True:
            n["ticks"] += 1
            if node.tick(bb) is not Status.RUNNING:
                break
        self.assertEqual(n["ticks"], 3)

    def test_action_exception_becomes_failure(self):
        bb = Blackboard()
        st = Action("boom", lambda b: 1 / 0).tick(bb)
        self.assertIs(st, Status.FAILURE)
        self.assertIn("boom", bb.get("last_error"))


class TestFixtureTree(unittest.TestCase):
    def test_nominal(self):
        ops = FakeOps()
        outcome, _, _ = run_fixture_mission(ops)
        self.assertEqual(outcome, SUCCESS)
        self.assertEqual(ops.calls, ["observe", "localise", "grasp", "transit", "place", "verify"])

    def test_transient_miss_reobserve_recovers(self):
        ops = FakeOps(obs=[Observation(False), GOOD])
        outcome, bb, _ = run_fixture_mission(ops)
        self.assertEqual(outcome, SUCCESS)
        self.assertEqual(ops.calls.count("observe"), 2)
        self.assertNotIn("recalibrate", ops.calls)

    def test_high_sigma_reobserve_recovers(self):
        ops = FakeOps(obs=[Observation(True, 2.0, 0.1), GOOD])
        outcome, _, _ = run_fixture_mission(ops)
        self.assertEqual(outcome, SUCCESS)

    def test_persistent_noise_exhausts_reobserve_then_stops(self):
        ops = FakeOps(obs=[Observation(False)])
        outcome, _, _ = run_fixture_mission(ops, TreeConfig(max_reobserve=3))
        self.assertEqual(outcome, SAFE_STOP)
        self.assertIn("safe_halt", ops.calls)
        self.assertNotIn("grasp", ops.calls)

    def test_marker_drift_recalibrates_not_reobserves(self):
        ops = FakeOps(obs=[Observation(True, 0.1, 3.0), GOOD])
        outcome, _, _ = run_fixture_mission(ops)
        self.assertEqual(outcome, SUCCESS)
        self.assertEqual(ops.calls.count("recalibrate"), 1)
        self.assertEqual(ops.calls.count("observe"), 2)

    def test_persistent_drift_stops(self):
        ops = FakeOps(obs=[Observation(True, 0.1, 3.0)])
        outcome, _, _ = run_fixture_mission(ops)
        self.assertEqual(outcome, SAFE_STOP)
        self.assertEqual(ops.calls.count("recalibrate"), 1)
        self.assertNotIn("grasp", ops.calls)

    def test_failed_recalibration_stops(self):
        ops = FakeOps(obs=[Observation(True, 0.1, 3.0)], recal=False)
        outcome, _, _ = run_fixture_mission(ops)
        self.assertEqual(outcome, SAFE_STOP)

    def test_missed_grasp_regrasps_once(self):
        ops = FakeOps(grasp=[(False, "Missed grasp (lift gain 0.0 mm)"), (True, "")])
        outcome, _, _ = run_fixture_mission(ops)
        self.assertEqual(outcome, SUCCESS)
        self.assertEqual(ops.calls.count("grasp"), 2)
        self.assertIn("release", ops.calls)

    def test_repeated_missed_grasp_stops(self):
        ops = FakeOps(grasp=[(False, "Missed grasp (lift gain 0.0 mm)")])
        outcome, _, _ = run_fixture_mission(ops)
        self.assertEqual(outcome, SAFE_STOP)
        self.assertEqual(ops.calls.count("grasp"), 2)
        self.assertNotIn("transit", ops.calls)

    def test_collision_ik_in_transit_stops_without_retry(self):
        ops = FakeOps(transit=[(False, "IK rejected")])
        outcome, _, _ = run_fixture_mission(ops)
        self.assertEqual(outcome, SAFE_STOP)
        self.assertEqual(ops.calls.count("transit"), 1)
        self.assertNotIn("place", ops.calls)

    def test_place_collision_stops(self):
        ops = FakeOps(place=[(False, "collision")])
        outcome, _, _ = run_fixture_mission(ops)
        self.assertEqual(outcome, SAFE_STOP)
        self.assertNotIn("verify", ops.calls)

    def test_verify_failure_never_claims_success(self):
        ops = FakeOps(verify=[(False, "outside tolerance")])
        outcome, bb, _ = run_fixture_mission(ops)
        self.assertEqual(outcome, SAFE_STOP)
        self.assertEqual(bb.get("fault"), "verify_failed")

    def test_ops_exception_becomes_safe_stop(self):
        class Boom(FakeOps):
            def observe(self): raise RuntimeError("camera down")
        outcome, bb, _ = run_fixture_mission(Boom())
        self.assertEqual(outcome, SAFE_STOP)
        self.assertIn("camera down", bb.get("last_error"))


if __name__ == "__main__":
    unittest.main()
