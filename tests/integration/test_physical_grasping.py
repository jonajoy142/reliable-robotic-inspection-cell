"""Integration tests for MuJoCo physical contact grasping and fault scenarios."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import (  # noqa: E402
    CollisionChecker,
    FaultConfig,
    FaultType,
    ForwardKinematics,
    GraspState,
    GripperController,
    InverseKinematicsSolver,
    ObjectManager,
    PickAndPlaceExecutor,
    RobotController,
    load_model,
    load_simulation_config,
)


class TestPhysicalGrasping(unittest.TestCase):
    """Verify real contact-based grasping, lifting, slipping, and dropping."""

    def _build_executor(self) -> PickAndPlaceExecutor:
        cfg = load_simulation_config()
        model, data = load_model(cfg.model.path)
        fk = ForwardKinematics(model, cfg.model.end_effector_site, cfg.model.joints)
        ik = InverseKinematicsSolver.from_config(fk, cfg.ik)
        arm = RobotController(model, data, fk, cfg.model.actuators, cfg.controller)
        gripper = GripperController(model, data, cfg.gripper)
        checker = CollisionChecker.from_config(model, cfg.collision, fk)
        objects = ObjectManager(
            model,
            data,
            cfg.objects,
            finger_pad_geoms=cfg.gripper.finger_pad_geoms,
            support_geom=cfg.pick_and_place.support_geom,
        )
        arm.set_configuration_deg(cfg.simulation.initial_angles_deg)
        gripper.set_configuration_width_m(cfg.gripper.open_width_m)
        return PickAndPlaceExecutor(
            model, data, fk, ik, arm, gripper, checker, objects, cfg.pick_and_place
        )

    def test_successful_grasp_lift_and_transport_of_block_and_cylinder(self) -> None:
        for obj_name in ("part_block", "part_cylinder"):
            ex = self._build_executor()
            res = ex.execute(object_name=obj_name)
            self.assertTrue(res.success, msg=f"{obj_name}: {res.reason}")
            self.assertIsNotNone(res.grasp_verification)
            assert res.grasp_verification is not None
            self.assertEqual(res.grasp_verification.state, GraspState.OBJECT_GRASPED)
            self.assertTrue(res.grasp_verification.left_finger_contact)
            self.assertTrue(res.grasp_verification.right_finger_contact)
            self.assertGreater(res.grasp_verification.height_gain_m, 0.06)

    def test_missed_grasp_and_insufficient_closure_detected(self) -> None:
        for fault_type in (FaultType.MISSED_GRASP, FaultType.INSUFFICIENT_CLOSURE):
            ex = self._build_executor()
            res = ex.execute(
                object_name="part_block",
                fault=FaultConfig(fault_type=fault_type),
            )
            self.assertFalse(res.success)
            self.assertEqual(res.failure_stage, "GRASP_VERIFICATION")
            assert res.grasp_verification is not None
            self.assertEqual(res.grasp_verification.state, GraspState.GRIPPER_CLOSED_EMPTY)

    def test_low_friction_slip_fails_lift_grasp_verification(self) -> None:
        ex = self._build_executor()
        res = ex.execute(
            object_name="part_block",
            fault=FaultConfig(fault_type=FaultType.LOW_FRICTION_SLIP),
        )
        self.assertFalse(res.success)
        self.assertEqual(res.failure_stage, "GRASP_VERIFICATION")
        assert res.grasp_verification is not None
        self.assertFalse(res.grasp_verification.is_grasped)

    def test_transport_drop_detected_as_object_dropped(self) -> None:
        ex = self._build_executor()
        res = ex.execute(
            object_name="part_block",
            fault=FaultConfig(fault_type=FaultType.TRANSPORT_DROP),
        )
        self.assertFalse(res.success)
        self.assertEqual(res.failure_stage, "TRANSPORT_VERIFICATION")
        assert res.grasp_verification is not None
        self.assertEqual(res.grasp_verification.state, GraspState.OBJECT_GRASPED)
        assert res.transport_verification is not None
        self.assertEqual(res.transport_verification.state, GraspState.OBJECT_DROPPED)

    def test_midair_release_drops_object_under_gravity(self) -> None:
        ex = self._build_executor()
        spec = ex.objects.get_spec("part_block")
        p0 = ex.objects.get_pose("part_block").position_m
        grasp = np.array([p0[0], p0[1], p0[2] + spec.grasp_z_offset_m])
        approach = np.array([p0[0], p0[1], 0.46])
        lift = np.array([p0[0], p0[1], 0.50])

        for tgt in (approach, grasp):
            ik_res = ex.ik_solver.solve(
                tgt, initial_angles_rad=ex.arm_controller.get_actual_joint_positions_rad()
            )
            ex.arm_controller.move_to_rad(ik_res.joint_angles_rad, duration_s=0.8)

        ex.gripper.close(duration_s=0.5)
        for _ in range(150):
            mujoco.mj_step(ex.model, ex.data)

        lift_res = ex.ik_solver.solve(
            lift, initial_angles_rad=ex.arm_controller.get_actual_joint_positions_rad()
        )
        ex.arm_controller.move_to_rad(lift_res.joint_angles_rad, duration_s=0.8)
        held_z = float(ex.objects.get_pose("part_block").position_m[2])
        self.assertGreater(held_z, 0.46)

        # Open completely while stationary in mid-air and verify gravity drops it onto table.
        ex.gripper.open(width_m=ex.gripper.ctrl_max_m, duration_s=0.4)
        for _ in range(250):
            mujoco.mj_step(ex.model, ex.data)

        released_pose = ex.objects.get_pose("part_block")
        released_contacts = ex.objects.get_contacts("part_block")
        self.assertAlmostEqual(float(released_pose.position_m[2]), 0.375, delta=0.002)
        self.assertLess(released_pose.speed_m_s, 0.01)
        self.assertFalse(released_contacts.left_finger_contact)
        self.assertFalse(released_contacts.right_finger_contact)
        self.assertTrue(released_contacts.support_contact)


if __name__ == "__main__":
    unittest.main()
