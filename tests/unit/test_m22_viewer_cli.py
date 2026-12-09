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

    def test_late_start_is_not_fast_forwarded(self):
        import time

        d = _Data()
        v = PacedViewer(_Handle(), d, speed=1.0, fps=1e9)
        v.sync()
        time.sleep(0.4)  # off-physics wall time (perception/IK)
        d.time = 0.05
        v.sync()
        t0 = time.perf_counter()
        d.time = 0.15  # 0.1 sim-s must still take ~0.1 wall-s, not be skipped as "catch-up"
        v.sync()
        self.assertGreater(time.perf_counter() - t0, 0.05)

    def test_pacing_is_smooth_not_bursty(self):
        import time

        class Clk(_Data):
            time = 0.0

        h, d = _Handle(), Clk()
        v = PacedViewer(h, d, speed=1.0, fps=50.0)
        stamps, t0 = [], time.perf_counter()
        for _ in range(150):  # 0.3 sim-s in 2 ms physics steps, stepped far faster than real time
            d.time += 0.002
            n = h.syncs
            v.sync()
            if h.syncs != n:
                stamps.append(time.perf_counter())
        wall = time.perf_counter() - t0
        self.assertGreater(wall, 0.27)  # held to ~1x real time
        self.assertLess(wall, 0.45)
        gaps = [b - a for a, b in zip(stamps, stamps[1:])]
        self.assertGreaterEqual(len(stamps), 10)
        self.assertLess(max(gaps), 0.04)  # old behaviour: 0.1 s sleeps between bursts

    def test_dwell_syncs_and_returns(self):
        h = _Handle()
        v = PacedViewer(h, _Data(), speed=0.0, fps=1e9)
        v.dwell(0.1, poll_s=0.01)
        self.assertGreater(h.syncs, 2)

    def test_cycle_flags(self):
        a = demo.build_parser().parse_args(["--viewer", "--scenario", "nominal", "--cycles", "2", "--speed", "1"])
        self.assertEqual((a.cycles, a.motion_scale, a.cycle_pause), (2, None, 3.0))


class TestKeepArm(unittest.TestCase):
    def test_reset_scene_keep_arm_does_not_snap_home(self):
        import numpy as np
        from application import FixtureTaskCell

        cell = FixtureTaskCell(arm_type="6dof")
        cell.controller.move_to_rad(cell._observe_q, duration_s=0.5)
        q = cell.controller.get_actual_joint_positions_rad().copy()
        cell.reset_scene(keep_arm=True)
        self.assertLess(float(np.max(np.abs(cell.controller.get_actual_joint_positions_rad() - q))), 0.02)
        cell.reset_scene()
        self.assertGreater(float(np.max(np.abs(cell.controller.get_actual_joint_positions_rad() - q))), 0.05)


class TestTasksAndModel(unittest.TestCase):
    def test_task_flag_selects_independent_workflows(self):
        P = demo.build_parser().parse_args
        self.assertEqual(P(["--viewer"]).task, "fixture")
        a = P(["--viewer", "--task", "sorting", "--object", "part_cylinder", "--defect", "line"])
        self.assertEqual((a.task, a.object, a.defect), ("sorting", "part_cylinder", "line"))

    def test_arm_visuals_complete_and_inert_in_both_scenes(self):
        import mujoco

        names = ["base_visual", "base_flange_vis", "pedestal_vis", "base_column", "shoulder_hub_vis", "upper_arm_link", "elbow_hub_vis",
                 "forearm_link", "wrist_hub_vis", "wrist_roll_link", "wrist_pitch_hub_vis", "tool_flange_vis", "gripper_palm_vis",
                 "left_finger_vis", "right_finger_vis"]
        for f in ("fixture_task_6dof", "sorting_task_6dof"):
            m = mujoco.MjModel.from_xml_path(str(_ROOT_DIR / "simulation" / "models" / f"{f}.xml"))
            for n in names:
                gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
                self.assertGreaterEqual(gid, 0, f"{f}: missing {n}")
                if n.endswith("_vis") and n != "gripper_palm_vis" and not n.startswith(("left", "right")):
                    self.assertEqual((m.geom_contype[gid], m.geom_conaffinity[gid]), (0, 0))
            # the pedestal must reach the turret: no floating arm (pedestal top == robot_base + 0.18)
            ped = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pedestal_vis")
            base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot_base")
            self.assertAlmostEqual(m.geom_pos[ped][2] + m.geom_size[ped][1], 0.18, places=6)
            self.assertAlmostEqual(m.body_pos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "yaw_turret")][2], 0.18, places=6)
            self.assertGreaterEqual(base, 0)


class TestHandover(unittest.TestCase):
    def test_start_from_command_has_no_setpoint_step(self):
        import mujoco
        import numpy as np
        from application import FixtureTaskCell

        cell = FixtureTaskCell(arm_type="6dof")
        ctl = cell.controller
        ids = ctl.actuator_ids
        q0 = ctl.get_actual_joint_positions_rad()
        orig, first = mujoco.mj_step, {}

        def first_step(flag):
            lead = q0 + 0.02  # command leading the arm, as after a QP contact phase
            ctl.data.ctrl[ids] = lead
            first.clear()

            def spy(m, d, *a, **k):
                first.setdefault("u", d.ctrl[ids].copy())
                return orig(m, d, *a, **k)

            mujoco.mj_step = spy
            try:
                ctl.move_to_rad(q0 + 0.5, duration_s=1.0, start_from_command=flag, settle_steps=0)
            finally:
                mujoco.mj_step = orig
            return float(np.max(np.abs(first["u"] - lead)))

        self.assertLess(first_step(True), 1e-3)  # continues from the command
        self.assertGreater(first_step(False), 0.015)  # old behaviour: setpoint snaps back to the measured pose


if __name__ == "__main__":
    unittest.main()
