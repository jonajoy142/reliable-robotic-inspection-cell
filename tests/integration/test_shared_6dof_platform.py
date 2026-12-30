"""Integration tests for M13.5 shared 6-DOF robot platform across Task 1 and Task 2."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import mujoco

_ROOT_DIR = Path(__file__).resolve().parents[2]
_SRC_DIR = _ROOT_DIR / "src"
for _p in (_SRC_DIR, _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from application import DEFAULT_YOLO_WEIGHTS, FixtureTaskCell, ReliableInspectionRunner  # noqa: E402
from manipulation import (  # noqa: E402
    CollisionChecker,
    ForwardKinematics,
    GripperController,
    InverseKinematicsSolver,
    ObjectManager,
    PickAndPlaceExecutor,
    PoseInverseKinematicsSolver,
    RobotController,
    load_model,
    load_simulation_config,
)


class Shared6DOFPlatformIntegrationTests(unittest.TestCase):
    """Verify Task 1 (defect sorting) and Task 2 (fixture placement) share one 6-DOF robot."""

    def test_both_applications_load_identical_6dof_robot_definition(self) -> None:
        sort_cfg = load_simulation_config(_ROOT_DIR / "config" / "sorting_6dof.yaml")
        m_sort, _ = load_model(sort_cfg.model.path)
        cell_fix = FixtureTaskCell(arm_type="6dof")
        m_fix = cell_fix.model

        # Identical 6 arm joints + 2 gripper joints and 7 actuators in both compiled cells.
        arm_and_grip_joints = tuple(sort_cfg.model.joints) + tuple(sort_cfg.gripper.joints)
        for name in arm_and_grip_joints:
            id_s = mujoco.mj_name2id(m_sort, mujoco.mjtObj.mjOBJ_JOINT, name)
            id_f = mujoco.mj_name2id(m_fix, mujoco.mjtObj.mjOBJ_JOINT, name)
            self.assertGreaterEqual(id_s, 0, f"Missing joint {name} in sorting_task_6dof")
            self.assertGreaterEqual(id_f, 0, f"Missing joint {name} in fixture_task_6dof")
            self.assertEqual(m_sort.jnt_range[id_s].tolist(), m_fix.jnt_range[id_f].tolist())

        all_actuators = tuple(sort_cfg.model.actuators) + (sort_cfg.gripper.actuator,)
        for name in all_actuators:
            id_s = mujoco.mj_name2id(m_sort, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            id_f = mujoco.mj_name2id(m_fix, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            self.assertGreaterEqual(id_s, 0, f"Missing actuator {name} in sorting_task_6dof")
            self.assertGreaterEqual(id_f, 0, f"Missing actuator {name} in fixture_task_6dof")
            self.assertEqual(m_sort.actuator_gainprm[id_s].tolist(), m_fix.actuator_gainprm[id_f].tolist())
            self.assertEqual(m_sort.actuator_forcerange[id_s].tolist(), m_fix.actuator_forcerange[id_f].tolist())

        # Shared gripper accommodates every sorting object diagonal <= open_width_m = 0.080 m.
        self.assertLessEqual(sort_cfg.gripper.open_width_m, sort_cfg.gripper.max_width_m)
        for name, spec in sort_cfg.objects.items():
            self.assertLess(
                spec.width_m,
                sort_cfg.gripper.open_width_m,
                f"Sorting part {name} width {spec.width_m} m exceeds open_width_m",
            )

    @unittest.skipUnless(DEFAULT_YOLO_WEIGHTS.exists(), "YOLO weights not present")
    def test_6dof_task1_defect_sorting_and_pose_relaxation_reachable(self) -> None:
        runner = ReliableInspectionRunner(config_path=_ROOT_DIR / "config" / "sorting_6dof.yaml")
        self.assertEqual(runner.arm_type, "6dof")

        # Single-part sorting on both near nominal pose (vertical 6D IK) and far table edge (relaxed tilt).
        res_near = runner.run_trial(
            trial_name="m13_5_task1_near",
            mode="proposed",
            object_name="part_block",
            randomise=True,
            seed=7,
        )
        self.assertEqual(res_near.arm_type, "6dof")
        self.assertEqual(res_near.succeeded, 1, f"Task 1 6-DOF failed on seed=7 part_block: {res_near.records}")
        self.assertEqual(res_near.records[0].final_status, "SUCCESS")

        # Far table edge where vertical wrist orientation reaches limit and collision-free tilt succeeds.
        res_far = runner.run_trial(
            trial_name="m13_5_task1_far",
            mode="proposed",
            object_name="part_small_block",
            destination_xy=(0.45, 0.245),
            randomise=True,
            seed=7,
        )
        self.assertEqual(res_far.succeeded, 1, f"Task 1 6-DOF failed on far small_block: {res_far.records}")
        self.assertTrue(len(res_far.records[0].pose_relaxation_events) >= 4)

    def test_6dof_task2_precision_fixture_execution(self) -> None:
        cell = FixtureTaskCell(arm_type="6dof")
        res = cell.run_trial(
            bracket_xy_m=(0.45, -0.08),
            bracket_yaw_deg=75.0,
            fixture_yaw_deg=0.0,
            condition="randomised_yaw",
            seed=7,
        )
        self.assertTrue(res.executed, f"Task 2 6-DOF aborted: {res.abort_reason}")
        self.assertIsNotNone(res.placement)
        assert res.placement is not None
        self.assertTrue(res.placement.clearance_pass["5.0mm"])

    def test_6dof_unreachable_pose_reports_unreachable_no_position_fallback(self) -> None:
        cfg = load_simulation_config(_ROOT_DIR / "config" / "sorting_6dof.yaml")
        model, data = load_model(cfg.model.path)
        fk = ForwardKinematics(model, cfg.model.end_effector_site, cfg.model.joints)
        ik = InverseKinematicsSolver.from_config(fk, cfg.ik)
        pose_ik = PoseInverseKinematicsSolver.from_config(fk, cfg.ik)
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
        executor = PickAndPlaceExecutor(
            model=model,
            data=data,
            fk=fk,
            ik_solver=ik,
            arm_controller=arm,
            gripper=grip,
            collision_checker=cc,
            objects=objs,
            config=cfg.pick_and_place,
            pose_ik_solver=pose_ik,
        )
        ok, sol, msg, tilt = executor._solve_valid_ee_target([1.40, 0.0, 0.40])
        self.assertFalse(ok)
        self.assertIsNone(sol)
        self.assertIn("6D pose IK unreachable", msg)
        self.assertEqual(tilt, 0.0)


if __name__ == "__main__":
    unittest.main()
