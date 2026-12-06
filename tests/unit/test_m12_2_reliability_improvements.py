"""M12.2 regression tests for adaptive approach width, placement clearance, and recovery safety."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_ROOT_DIR = Path(__file__).resolve().parents[2]
_SRC_DIR = _ROOT_DIR / "src"
for _p in (_SRC_DIR, _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from manipulation import (  # noqa: E402
    CollisionChecker,
    ForwardKinematics,
    GripperController,
    InverseKinematicsSolver,
    ObjectManager,
    PickAndPlaceExecutor,
    RobotController,
    load_model,
    load_simulation_config,
)
from perception import set_body_free_pose  # noqa: E402
from tools.wilson_ci import summarize_results, wilson_ci  # noqa: E402
from verification import allocate_bin_slot, get_alternate_bin_slots  # noqa: E402


class TestM122ReliabilityImprovements(unittest.TestCase):
    """Regression suite covering every physical failure mode diagnosed in M12.2."""

    def _build_cell(self):
        cfg = load_simulation_config()
        model, data = load_model(cfg.model.path)
        fk = ForwardKinematics(model, cfg.model.end_effector_site, cfg.model.joints)
        ik = InverseKinematicsSolver.from_config(fk, cfg.ik)
        arm = RobotController(model, data, fk, cfg.model.actuators, cfg.controller)
        grip = GripperController(model, data, cfg.gripper)
        cc = CollisionChecker.from_config(model, cfg.collision, fk)
        objs = ObjectManager(
            model,
            data,
            cfg.objects,
            finger_pad_geoms=cfg.gripper.finger_pad_geoms,
            support_geom=cfg.pick_and_place.support_geom,
        )
        arm.set_configuration_deg(cfg.simulation.initial_angles_deg)
        grip.set_configuration_width_m(cfg.gripper.open_width_m)
        executor = PickAndPlaceExecutor(
            model, data, fk, ik, arm, grip, cc, objs, cfg.pick_and_place
        )
        return cfg, model, data, fk, ik, cc, executor

    def test_collision_checker_finger_width_and_clearance_margin(self) -> None:
        _, _, _, _, ik, cc, _ = self._build_cell()
        # Exact pose from low_friction_slip seed=37 drop in front of defect_bin_front.
        res = ik.solve([0.4665, 0.1072, 0.387])
        self.assertTrue(res.converged)

        rep_wide = cc.check_configuration(res.joint_angles_rad, finger_width_m=0.080)
        self.assertFalse(rep_wide.is_collision_free)
        self.assertIn("defect_bin_front", rep_wide.summary)

        # 0.068 m has < 1 mm wall clearance, so 4.5 mm planning margin rejects it while 0.056 m passes.
        rep_tight = cc.check_configuration(
            res.joint_angles_rad, finger_width_m=0.068, min_clearance_m=0.0045
        )
        self.assertFalse(rep_tight.is_collision_free)

        rep_safe = cc.check_configuration(
            res.joint_angles_rad, finger_width_m=0.056, min_clearance_m=0.0045
        )
        self.assertTrue(rep_safe.is_collision_free)

    def test_adaptive_approach_width_recovers_bin_front_drop(self) -> None:
        _, model, data, _, _, _, executor = self._build_cell()
        set_body_free_pose(model, data, "part_block", (0.4665, 0.1072, 0.375), 0.25)
        mujoco.mj_forward(model, data)

        fail_res = executor.execute(
            object_name="part_block",
            destination_xy=(0.270, 0.245),
            adaptive_approach_width=False,
        )
        self.assertFalse(fail_res.success)
        self.assertEqual(fail_res.failure_stage, "DESCEND_TO_GRASP")

        # Reset and verify adaptive approach width clears defect_bin_front cleanly.
        _, model2, data2, _, _, _, executor2 = self._build_cell()
        set_body_free_pose(model2, data2, "part_block", (0.4665, 0.1072, 0.375), 0.25)
        mujoco.mj_forward(model2, data2)
        ok_res = executor2.execute(
            object_name="part_block",
            destination_xy=(0.270, 0.245),
            adaptive_approach_width=True,
        )
        self.assertTrue(ok_res.success, msg=ok_res.reason)
        self.assertIsNotNone(ok_res.placement_verification)

    def test_adaptive_placement_resolves_uncertain_bin_overhang_and_retreats_cleanly(self) -> None:
        # Baseline (non-adaptive) hits forearm overhang collision at UNCERTAIN slot (0.630, 0.365),
        # and M12.2 executor safely lifts vertically clear above bin walls before failing.
        _, model, data, fk, _, _, executor = self._build_cell()
        set_body_free_pose(model, data, "part_small_block", (0.6446, 0.0330, 0.368), 0.1)
        mujoco.mj_forward(model, data)

        base_res = executor.execute(
            object_name="part_small_block",
            destination_xy=(0.630, 0.365),
            adaptive_placement=False,
        )
        self.assertFalse(base_res.success)
        self.assertEqual(base_res.failure_stage, "PLACE_DESCEND")
        ee_after_abort = fk.compute_ee_position(data)
        self.assertGreater(float(ee_after_abort[2]), 0.450)

        # Proposed (adaptive placement) resolves to an unobstructed inner slot in UNCERTAIN bin.
        _, model2, data2, _, _, _, executor2 = self._build_cell()
        set_body_free_pose(model2, data2, "part_small_block", (0.6446, 0.0330, 0.368), 0.1)
        mujoco.mj_forward(model2, data2)
        alt_slots = get_alternate_bin_slots("UNCERTAIN", (0.630, 0.365))
        self.assertEqual(alt_slots, ((0.630, 0.245), (0.630, 0.305)))

        ok_res = executor2.execute(
            object_name="part_small_block",
            destination_xy=(0.630, 0.365),
            adaptive_placement=True,
            alternate_destinations_xy=alt_slots,
        )
        self.assertTrue(ok_res.success, msg=ok_res.reason)
        self.assertIn(ok_res.destination_xy, ((0.630, 0.245), (0.630, 0.305)))

    def test_allocate_and_alternate_bin_slots_preserve_baseline_order(self) -> None:
        counts = {"PASS": 0, "DEFECT": 0, "UNCERTAIN": 0}
        _, slot0 = allocate_bin_slot("UNCERTAIN", counts)
        self.assertEqual(slot0, (0.63, 0.365))
        self.assertEqual(
            get_alternate_bin_slots("UNCERTAIN", slot0),
            ((0.63, 0.245), (0.63, 0.305)),
        )

    def test_wilson_ci_intervals_and_results_summary(self) -> None:
        rate0, lo0, hi0 = wilson_ci(0, 10)
        self.assertAlmostEqual(rate0, 0.0, places=3)
        self.assertAlmostEqual(lo0, 0.0, places=3)
        self.assertAlmostEqual(hi0, 27.753, places=3)

        rate60, lo60, hi60 = wilson_ci(60, 60)
        self.assertAlmostEqual(rate60, 100.0, places=3)
        self.assertAlmostEqual(lo60, 93.983, places=3)
        self.assertAlmostEqual(hi60, 100.0, places=3)

        rows = summarize_results(_ROOT_DIR / "benchmarks" / "reliability_results.json")
        self.assertEqual(len(rows), 14)
        for row in rows:
            self.assertLessEqual(row["wilson_95_low_pct"], row["task_rate_pct"])
            self.assertLessEqual(row["task_rate_pct"], row["wilson_95_high_pct"])

    def test_seeded_pick_and_place_execution_is_bitwise_deterministic(self) -> None:
        results = []
        for _ in range(2):
            _, model, data, _, _, _, executor = self._build_cell()
            set_body_free_pose(model, data, "part_small_block", (0.6446, 0.0330, 0.368), 0.1)
            mujoco.mj_forward(model, data)
            alt_slots = get_alternate_bin_slots("UNCERTAIN", (0.630, 0.365))
            res = executor.execute(
                object_name="part_small_block",
                destination_xy=(0.630, 0.365),
                adaptive_placement=True,
                alternate_destinations_xy=alt_slots,
            )
            self.assertTrue(res.success, msg=res.reason)
            results.append(res)

        np.testing.assert_allclose(results[0].final_object_xyz, results[1].final_object_xyz, atol=1e-12)
        self.assertEqual(results[0].destination_xy, results[1].destination_xy)
        assert results[0].grasp_verification is not None and results[1].grasp_verification is not None
        self.assertEqual(
            results[0].grasp_verification.opening_width_m,
            results[1].grasp_verification.opening_width_m,
        )


if __name__ == "__main__":
    unittest.main()
