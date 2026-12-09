"""M22 unit tests: telemetry frames/stream, fault-injector state machine, HUD render, KPI tracker."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

_ROOT_DIR = Path(__file__).resolve().parents[2]
for _p in (_ROOT_DIR / "src", _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from task_execution.fixture_tree import SAFE_STOP, SUCCESS, Observation, TreeConfig  # noqa: E402
from telemetry.fault_injector import COMMANDS, FaultInjector  # noqa: E402
from telemetry.hud import render, strip_ansi  # noqa: E402
from telemetry.recorder import KPITracker, TelemetryRecorder, run_instrumented_mission  # noqa: E402
from telemetry.stream import TelemetryFrame, TelemetryStream  # noqa: E402
from tests.unit.test_m19_behavior_tree import FakeOps  # noqa: E402


class StubOps(FakeOps):
    """FakeOps + the M22 fault hooks of CellOps (records calls)."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.sample_hook = None
        self.slip_pending_mm = 0.0
        self.occlude_pending = 0
        self.state = {}

    def set_noise(self, mm): self.state["noise"] = mm
    def set_marker_drift(self, mm): self.state["drift"] = mm
    def occlude(self, n): self.occlude_pending = n; self.state["occlude"] = n
    def arm_slip(self, mm): self.slip_pending_mm = mm; self.state["slip"] = mm
    def set_jam(self, on): self.state["jam"] = on
    def clear_faults(self): self.state.clear(); self.slip_pending_mm = 0.0; self.occlude_pending = 0


def _frame(**kw):
    base = dict(tick=1, node="Gate", status="SUCCESS", cycle_ms=12.0)
    base.update(kw)
    return TelemetryFrame(**base)


class TestStream(unittest.TestCase):
    def test_ring_buffer_keeps_latest(self):
        s = TelemetryStream(ring_size=3)
        for i in range(5):
            s.emit(_frame(tick=i))
        self.assertEqual([f.tick for f in s.frames()], [2, 3, 4])
        self.assertEqual(s.latest.tick, 4)
        self.assertEqual(s.count, 5)

    def test_jsonl_roundtrip_and_nonfinite_sanitised(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.jsonl"
            with TelemetryStream(jsonl_path=path) as s:
                s.emit(_frame(sigma_mm=0.3, h_min_mm=float("inf"), faults=("noise",)))
                s.emit(_frame(tick=2, outcome=SUCCESS))
            rows = TelemetryStream.read_jsonl(path)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["sigma_mm"], 0.3)
        self.assertIsNone(rows[0]["h_min_mm"])
        self.assertEqual(rows[0]["faults"], ["noise"])
        self.assertEqual(rows[1]["outcome"], SUCCESS)
        self.assertEqual(set(rows[0]), set(TelemetryFrame(1, "n", "s", 0.0).to_dict()))

    def test_subscriber_called(self):
        got = []
        s = TelemetryStream()
        s.subscribe(got.append)
        s.emit(_frame())
        self.assertEqual(len(got), 1)


class TestInjector(unittest.TestCase):
    def test_unknown_command_rejected(self):
        with self.assertRaises(ValueError):
            FaultInjector().submit("explode")

    def test_inactive_poll_is_noop(self):
        ops = StubOps()
        inj = FaultInjector()
        self.assertEqual(inj.poll(ops, 5), [])
        self.assertEqual(ops.state, {})
        self.assertEqual(inj.active(), ())

    def test_apply_defaults_and_clear(self):
        ops, inj = StubOps(), FaultInjector()
        for c in ("noise", "drift", "jam"):
            inj.submit(c)
        inj.poll(ops, 0)
        self.assertEqual(ops.state, {"noise": 0.7, "drift": 3.0, "jam": True})
        self.assertEqual(inj.active(), ("drift", "jam", "noise"))
        inj.submit("clear")
        inj.poll(ops, 1)
        self.assertEqual(ops.state, {})
        self.assertEqual(inj.active(), ())

    def test_tick_synchronised(self):
        ops, inj = StubOps(), FaultInjector()
        inj.submit("noise", 1.5, at_tick=3)
        inj.poll(ops, 2)
        self.assertEqual(ops.state, {})
        inj.poll(ops, 3)
        self.assertEqual(ops.state, {"noise": 1.5})
        self.assertEqual(inj.log, [(3, "noise", 1.5)])

    def test_one_shot_faults_retire_when_consumed(self):
        ops, inj = StubOps(), FaultInjector()
        inj.submit("slip")
        inj.submit("occlude", 2)
        inj.poll(ops, 0)
        self.assertEqual(inj.active(), ("occlude", "slip"))
        ops.slip_pending_mm = 0.0  # cell consumed the slip
        inj.poll(ops, 1)
        self.assertEqual(inj.active(), ("occlude",))
        ops.occlude_pending = 0
        inj.poll(ops, 2)
        self.assertEqual(inj.active(), ())

    def test_bind_reapplies_persistent_state_to_new_ops(self):
        ops, inj = StubOps(), FaultInjector()
        inj.submit("jam")
        inj.poll(ops, 0)
        fresh = StubOps()
        inj.bind(fresh)
        self.assertEqual(fresh.state, {"jam": True})

    def test_thread_safe_submission(self):
        ops, inj = StubOps(), FaultInjector()
        ts = [threading.Thread(target=lambda: [inj.submit("noise") for _ in range(100)]) for _ in range(4)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(len(inj.poll(ops, 0)), 400)

    def test_commands_cover_spec(self):
        self.assertEqual(set(COMMANDS), {"noise", "drift", "slip", "occlude", "jam", "clear"})


class TestRecorder(unittest.TestCase):
    def test_every_node_tick_becomes_a_frame_and_final_outcome(self):
        ops = StubOps(obs=[Observation(True, 0.2, 0.1)])
        rec = TelemetryRecorder(TelemetryStream())
        outcome, bb, trace = run_instrumented_mission(ops, TreeConfig(), rec)
        frames = rec.stream.frames()
        self.assertEqual(outcome, SUCCESS)
        self.assertEqual([(f.node, f.status) for f in frames[:-1]], trace)
        self.assertEqual([f.tick for f in frames], list(range(1, len(frames) + 1)))
        self.assertEqual(frames[-1].outcome, SUCCESS)
        self.assertTrue(all(f.outcome is None for f in frames[:-1]))
        gate = next(f for f in frames if f.node == "Gate")
        self.assertEqual((gate.sigma_mm, gate.marker_residual_mm), (0.2, 0.1))
        self.assertTrue(all(b.cycle_ms >= a.cycle_ms for a, b in zip(frames, frames[1:])))
        self.assertIsNone(ops.sample_hook)  # detached after the cycle

    def test_matches_uninstrumented_semantics(self):
        from task_execution.fixture_tree import run_fixture_mission

        kw = dict(place=[(False, "Jam: contact force 13.0 N exceeds limit")])
        o1, bb1, t1 = run_fixture_mission(StubOps(**kw), TreeConfig())
        o2, bb2, t2 = run_instrumented_mission(StubOps(**kw), TreeConfig(), TelemetryRecorder(TelemetryStream()))
        self.assertEqual((o1, t1), (o2, t2))
        self.assertEqual(o2, SAFE_STOP)

    def test_sample_hook_updates_contact_channels_and_active_faults(self):
        ops, inj = StubOps(), FaultInjector()
        inj.submit("jam")
        rec = TelemetryRecorder(TelemetryStream(), inj)
        rec.start_cycle(ops, __import__("task_execution.blackboard", fromlist=["x"]).Blackboard())
        for i in range(6):
            ops.sample_hook({"t": i * 0.008, "fz": 2.0, "fxy": 0.5, "slip_mm": 0.1, "h_min": 0.02})
        f = rec.stream.latest
        self.assertEqual(f.status, "RUNNING")
        self.assertAlmostEqual(f.h_min_mm, 20.0)
        self.assertEqual((f.fz_n, f.fxy_n, f.slip_mm, f.faults), (2.0, 0.5, 0.1, ("jam",)))
        self.assertEqual(rec.stream.count, 2)  # 1 per SAMPLE_EVERY samples: first and sixth

    def test_inf_barrier_margin_is_null(self):
        ops = StubOps()
        rec = TelemetryRecorder(TelemetryStream())
        rec.start_cycle(ops, __import__("task_execution.blackboard", fromlist=["x"]).Blackboard())
        ops.sample_hook({"t": 0, "fz": 0, "fxy": 0, "slip_mm": 0, "h_min": float("inf")})
        self.assertIsNone(rec.stream.latest.h_min_mm)

    def test_kpis(self):
        k = KPITracker()
        ops = StubOps(place=[(False, "Slip: x"), (True, "")])
        rec = TelemetryRecorder(TelemetryStream(), kpis=k)
        run_instrumented_mission(ops, TreeConfig(), rec)
        run_instrumented_mission(StubOps(place=[(False, "Jam: x")]), TreeConfig(), rec)
        self.assertEqual((k.cycles, k.successes, k.safe_stops, k.recoveries), (2, 1, 1, 1))
        self.assertAlmostEqual(k.success_rate, 0.5)
        self.assertGreater(k.mean_cycle_ms, 0.0)


class TestHUD(unittest.TestCase):
    LIM = {"gate_mm": 0.5, "drift_mm": 1.0, "force_n": 12.0, "slip_mm": 2.0}

    def test_render_contains_all_panels(self):
        k = KPITracker()
        f = _frame(node="Place", status="RUNNING", sigma_mm=0.7, marker_residual_mm=0.1, fz_n=3.0, fxy_n=1.0,
                   slip_mm=0.2, h_min_mm=25.0, faults=("noise",))
        txt = strip_ansi(render(f, [f], k, self.LIM))
        for needle in ("tick", "BT", "σ", "gate 0.50", "Fz", "Fxy", "slip", "h_min 25.0 mm SAFE", "faults noise", "KPI", "[q]uit"):
            self.assertIn(needle, txt)

    def test_render_handles_missing_channels_and_waiting(self):
        self.assertIn("waiting", render(None, [], KPITracker(), self.LIM))
        txt = strip_ansi(render(_frame(), [_frame()], KPITracker(), self.LIM, keys=False))
        self.assertIn("faults none", txt)
        self.assertNotIn("[q]uit", txt)

    def test_barrier_violation_flagged(self):
        txt = strip_ansi(render(_frame(h_min_mm=-1.0), [_frame()], KPITracker(), self.LIM))
        self.assertIn("VIOLATED", txt)


if __name__ == "__main__":
    unittest.main()
