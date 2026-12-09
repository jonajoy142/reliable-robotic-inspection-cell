"""M22 viewer: CLI compatibility and PacedViewer behaviour (no GUI needed)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_ROOT_DIR = Path(__file__).resolve().parents[2]
for _p in (_ROOT_DIR / "src", _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

sys.path.insert(0, str(_ROOT_DIR / "experiments"))
import run_m22_live_demo as demo  # noqa: E402
from telemetry.scenarios import SCENARIOS  # noqa: E402
from telemetry.viewer import PacedViewer  # noqa: E402


class _Data:
    time = 0.0


class _Handle:
    def __init__(self, run_for=None):
        self.syncs, self.run_for, self.raise_on_sync = 0, run_for, False

    def is_running(self):
        return self.run_for is None or self.syncs < self.run_for

    def sync(self):
        if self.raise_on_sync:
            raise RuntimeError("window gone")
        self.syncs += 1


class TestCLI(unittest.TestCase):
    def test_existing_headless_invocations_unchanged(self):
        a = demo.build_parser().parse_args(["--headless", "--scenario", "slip", "--jsonl", "x.jsonl", "--hud"])
        self.assertTrue(a.headless and a.hud and not a.viewer)
        self.assertEqual((a.scenario, a.jsonl), ("slip", "x.jsonl"))
        self.assertIsNone(demo.build_parser().parse_args(["--headless"]).scenario)  # main() resolves to nominal

    def test_viewer_flags(self):
        for sc in ("nominal", "jam"):
            a = demo.build_parser().parse_args(["--viewer", "--scenario", sc])
            self.assertTrue(a.viewer)
            self.assertEqual((a.scenario, a.speed, a.no_hold), (sc, 1.0, False))
        a = demo.build_parser().parse_args(["--viewer", "--speed", "0", "--no-hold"])
        self.assertEqual((a.scenario, a.speed, a.no_hold), (None, 0.0, True))

    def test_all_scenarios_accepted_and_bad_one_rejected(self):
        for sc in SCENARIOS:
            demo.build_parser().parse_args(["--viewer", "--scenario", sc])
        import contextlib
        import io

        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            demo.build_parser().parse_args(["--scenario", "explode"])

    def test_limits_default_without_ops(self):
        self.assertEqual(demo.limits_for()["gate_mm"], 0.5)


class TestPacedViewer(unittest.TestCase):
    def test_sync_forwards_and_counts(self):
        h, d = _Handle(), _Data()
        v = PacedViewer(h, d, speed=0.0, fps=1e9)
        for _ in range(5):
            v.sync()
        self.assertEqual((h.syncs, v.syncs), (5, 5))

    def test_repaints_are_throttled(self):
        h = _Handle()
        v = PacedViewer(h, _Data(), speed=0.0, fps=1.0)
        for _ in range(100):
            v.sync()
        self.assertEqual(h.syncs, 1)

    def test_is_running_tracks_window_and_latches_closed(self):
        h = _Handle(run_for=2)
        v = PacedViewer(h, _Data(), speed=0.0, fps=1e9)
        self.assertTrue(v.is_running())
        v.sync(); v.sync()
        self.assertFalse(v.is_running())
        h.run_for = None  # even if the handle claimed otherwise, closure is latched
        self.assertFalse(v.is_running())
        v.sync()
        self.assertEqual(h.syncs, 2)

    def test_sync_error_marks_closed_without_raising(self):
        h = _Handle()
        h.raise_on_sync = True
        v = PacedViewer(h, _Data(), speed=0.0, fps=1e9)
        v.sync()
        self.assertTrue(v.closed)
        self.assertFalse(v.is_running())

    def test_hold_returns_when_window_closes(self):
        v = PacedViewer(_Handle(run_for=3), _Data(), speed=0.0, fps=1e9)
        v.hold(poll_s=0.0)
        self.assertTrue(v.closed)


if __name__ == "__main__":
    unittest.main()
