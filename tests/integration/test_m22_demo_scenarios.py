"""M22: headless MuJoCo runs of every demo scenario with live telemetry and fault injection."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

_ROOT_DIR = Path(__file__).resolve().parents[2]
for _p in (_ROOT_DIR / "src", _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from application import FixtureTaskCell  # noqa: E402
from telemetry.scenarios import SCENARIOS, run_scenario  # noqa: E402
from telemetry.stream import TelemetryStream  # noqa: E402


class TestScenarios(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = FixtureTaskCell(arm_type="6dof")

    def run_s(self, name, **kw):
        r = run_scenario(self.cell, name, **kw)
        self.assertEqual(r.outcome, SCENARIOS[name][1], r.bb.get("fail_reason"))
        fr = r.stream.frames()
        self.assertEqual(fr[-1].outcome, r.outcome)
        return r, fr

    def test_nominal(self):
        r, fr = self.run_s("nominal")
        self.assertNotIn(("Gate", "FAILURE"), r.trace)
        self.assertTrue(all(f.faults == () for f in fr))  # injector inert
        samples = [f for f in fr if f.status == "RUNNING"]
        self.assertTrue(samples)
        self.assertTrue(all(f.h_min_mm is not None and f.h_min_mm > 0 for f in samples))
        self.assertEqual(r.recorder.kpis.recoveries, 0)
        self.assertTrue(any(f.sigma_mm is not None for f in fr))

    def test_noise_triggers_reobserve_recovery(self):
        r, fr = self.run_s("noise")
        self.assertIn(("Gate", "FAILURE"), r.trace)
        self.assertEqual(fr[0].faults, ("noise",))
        self.assertGreaterEqual(r.recorder.kpis.recoveries, 1)
        self.assertGreater(max(f.sigma_mm for f in fr if f.sigma_mm is not None), 0.5)

    def test_occlusion_triggers_reobserve_recovery(self):
        r, fr = self.run_s("occlude")
        self.assertIn(("Localise", "FAILURE"), r.trace)
        self.assertEqual(r.bb.get("fault"), None)
        self.assertNotIn("occlude", fr[-1].faults)  # one-shot retired once consumed

    def test_drift_recalibrates_once_then_safe_stops(self):
        r, fr = self.run_s("drift")
        self.assertEqual(r.bb.get("recalibrations"), 1)
        self.assertNotIn(("Grasp", "SUCCESS"), r.trace)
        self.assertGreater(max(f.marker_residual_mm for f in fr if f.marker_residual_mm is not None), 1.0)
        self.assertIn("drift", fr[-1].faults)  # persistent until cleared

    def test_slip_regrasp_recovery_succeeds(self):
        r, fr = self.run_s("slip")
        self.assertIn(("Place", "FAILURE"), r.trace)
        self.assertIn(("PutBack", "SUCCESS"), r.trace)
        self.assertEqual(r.bb.get("place_retries"), 1)
        self.assertGreaterEqual(max(f.slip_mm for f in fr if f.slip_mm is not None), 0.0)
        self.assertNotIn("slip", fr[-1].faults)  # one-shot consumed

    def test_jam_safe_stops_without_verify(self):
        r, fr = self.run_s("jam")
        self.assertEqual(r.bb.get("fault"), "jam")
        self.assertTrue(r.bb.get("fail_reason").startswith("Jam"))
        self.assertNotIn("Verify", [n for n, _ in r.trace])
        self.assertGreater(max(f.fz_n for f in fr if f.fz_n is not None), 0.0)
        self.assertIn("jam", fr[-1].faults)

    def test_jsonl_export_matches_ring(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "run.jsonl"
            r, fr = self.run_s("nominal", jsonl_path=path)
            rows = TelemetryStream.read_jsonl(path)
        self.assertEqual(len(rows), r.stream.count)
        self.assertEqual(rows[-1]["outcome"], "SUCCESS")
        self.assertEqual([x["tick"] for x in rows], [f.tick for f in fr])

    def test_faults_do_not_leak_into_next_run(self):
        run_scenario(self.cell, "jam")
        r, _ = self.run_s("nominal")  # fresh CellOps/injector: nominal path unaffected
        self.assertEqual(r.outcome, "SUCCESS")


if __name__ == "__main__":
    unittest.main()
