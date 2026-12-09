"""M22 viewer: the real mission syncs the viewer through every physics phase; closing it aborts cleanly."""

from __future__ import annotations

from pathlib import Path
import sys
import time
import unittest

_ROOT_DIR = Path(__file__).resolve().parents[2]
for _p in (_ROOT_DIR / "src", _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mujoco  # noqa: E402

from application import FixtureTaskCell  # noqa: E402
from telemetry.scenarios import run_scenario  # noqa: E402
from telemetry.viewer import PacedViewer  # noqa: E402


class FakeHandle:
    """Stands in for the GUI handle; counts syncs and the physics steps each one covers."""

    def __init__(self, close_after=None):
        self.syncs, self.close_after = 0, close_after
        self.sync_times: list[float] = []

    def is_running(self):
        return self.close_after is None or self.syncs < self.close_after

    def sync(self):
        self.syncs += 1


class TestViewerSync(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = FixtureTaskCell(arm_type="6dof")

    def _viewer(self, **kw):
        h = FakeHandle(**kw)
        return h, PacedViewer(h, self.cell.data, speed=0.0, fps=1e9)  # sync on every call

    def test_viewer_synced_through_whole_nominal_mission(self):
        h, v = self._viewer()
        steps = {"n": 0}
        orig = mujoco.mj_step
        mujoco.mj_step = lambda m, d, *a, **k: (steps.__setitem__("n", steps["n"] + 1), orig(m, d, *a, **k))[1]
        try:
            r = run_scenario(self.cell, "nominal", viewer=v)
        finally:
            mujoco.mj_step = orig
        self.assertEqual(r.outcome, "SUCCESS", r.bb.get("fail_reason"))
        self.assertGreater(steps["n"], 5000)
        self.assertGreaterEqual(h.syncs, 0.95 * steps["n"])  # every physics step of every phase is mirrored
        self.assertFalse(v.closed)

    def test_viewer_does_not_change_the_mission(self):
        plain = run_scenario(self.cell, "jam")
        _, v = self._viewer()
        shown = run_scenario(self.cell, "jam", viewer=v)
        self.assertEqual((plain.outcome, plain.trace), (shown.outcome, shown.trace))
        self.assertEqual(plain.bb.get("fail_reason"), shown.bb.get("fail_reason"))

    def test_closing_viewer_mid_mission_aborts_without_hanging(self):
        h, v = self._viewer(close_after=1500)
        t0 = time.time()
        r = run_scenario(self.cell, "nominal", viewer=v)
        self.assertLess(time.time() - t0, 30.0)
        self.assertTrue(v.closed)
        self.assertEqual(r.outcome, "FAILED_SAFE_STOP")
        self.assertEqual(h.syncs, 1500)  # no sync attempts after closure
        self.assertEqual(r.stream.latest.outcome, "FAILED_SAFE_STOP")  # telemetry still finalised

    def test_every_scenario_still_runs_headless_after_viewer_runs(self):
        _, v = self._viewer(close_after=200)
        run_scenario(self.cell, "nominal", viewer=v)
        self.assertEqual(run_scenario(self.cell, "nominal").outcome, "SUCCESS")


if __name__ == "__main__":
    unittest.main()
