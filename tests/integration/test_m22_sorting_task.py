"""M22: the sorting workflow runs on its own scene, independently of the fixture task."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_ROOT_DIR = Path(__file__).resolve().parents[2]
for _p in (_ROOT_DIR / "src", _ROOT_DIR, _ROOT_DIR / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mujoco  # noqa: E402

import run_m22_live_demo as demo  # noqa: E402
from application import DEFAULT_YOLO_WEIGHTS  # noqa: E402
from manipulation import load_model  # noqa: E402
from telemetry.viewer import PacedViewer  # noqa: E402


class _Handle:
    syncs = 0

    def is_running(self):
        return True

    def sync(self):
        self.syncs += 1


@unittest.skipUnless(DEFAULT_YOLO_WEIGHTS.exists(), "YOLO weights not present")
class TestSortingTask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = demo.sorting_runner()

    def _run(self, obj, defect=None):
        model, data = load_model(self.runner.sim_cfg.model.path)
        a = type("A", (), {"object": obj, "defect": defect})()
        h = _Handle()
        v = PacedViewer(h, data, speed=0.0, fps=1e9, motion_scale=3.0)
        res = self.runner.run_trial(trial_name="t", mode="proposed", object_name=obj, seed=1, randomise=obj is None,
                                    defect_overrides=demo.sorting_overrides(a), model=model, data=data, viewer=v)
        return res, h, model

    def test_sorting_scene_is_not_the_fixture_scene(self):
        _, _, model = self._run("part_block")
        bodies = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)}
        self.assertTrue({"pass_bin", "defect_bin", "uncertain_bin", "part_block"} <= bodies)
        self.assertFalse({"assembly_fixture", "machined_bracket", "reference_marker"} & bodies)

    def test_good_part_goes_to_pass_bin_and_defective_to_defect_bin(self):
        res, h, _ = self._run("part_cylinder")  # authored defect-free in the scene XML
        rec = res.records[0]
        self.assertEqual((rec.destination_label, rec.final_status), ("PASS", "SUCCESS"))
        self.assertGreater(h.syncs, 1000)  # the whole sort is mirrored to the viewer
        res, _, _ = self._run("part_cylinder", "line")
        self.assertEqual((res.records[0].destination_label, res.records[0].final_status), ("DEFECT", "SUCCESS"))

    def test_default_demo_sorts_all_six_parts_with_mixed_defects(self):
        res, h, model = self._run(None)
        self.assertEqual((res.total_processed, res.succeeded, res.failed), (6, 6, 0))
        bins = [r.destination_label for r in res.records]
        self.assertEqual(sorted(set(bins)), ["DEFECT", "PASS"])  # not all "good"
        self.assertEqual((bins.count("PASS"), bins.count("DEFECT")), (3, 3))
        self.assertTrue(all(r.placement_verified for r in res.records))  # earlier placements persist while later parts are sorted

    def test_demo_cli_defaults_are_all_parts_randomised(self):
        a = demo.build_parser().parse_args(["--viewer", "--task", "sorting"])
        self.assertEqual((a.object, a.defect, a.seed), (None, None, 1))
        self.assertIsNone(demo.sorting_overrides(a))


if __name__ == "__main__":
    unittest.main()
