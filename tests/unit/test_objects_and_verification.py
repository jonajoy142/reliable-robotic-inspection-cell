"""Unit tests for dynamic object stability and independent grasp/placement verifiers."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import mujoco

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import (  # noqa: E402
    ForwardKinematics,
    GraspState,
    GraspVerifier,
    GripperController,
    ObjectManager,
    PlacementOutcome,
    PlacementVerifier,
    RobotController,
    load_model,
    load_simulation_config,
)


class TestObjectsAndVerification(unittest.TestCase):
    """Verify table stability, contact detection, and independent verifier logic."""

    def setUp(self) -> None:
        self.cfg = load_simulation_config()
        self.model, self.data = load_model(self.cfg.model.path)
        self.fk = ForwardKinematics(
            self.model, self.cfg.model.end_effector_site, self.cfg.model.joints
        )
        self.arm = RobotController(
            self.model, self.data, self.fk, self.cfg.model.actuators, self.cfg.controller
        )
        self.gripper = GripperController(self.model, self.data, self.cfg.gripper)
        self.objects = ObjectManager(
            self.model,
            self.data,
            self.cfg.objects,
            finger_pad_geoms=self.cfg.gripper.finger_pad_geoms,
            support_geom=self.cfg.pick_and_place.support_geom,
        )
        self.grasp_verifier = GraspVerifier(
            self.fk, self.gripper, self.objects, self.cfg.pick_and_place
        )
        self.place_verifier = PlacementVerifier(self.objects, self.cfg.pick_and_place)

    def test_objects_rest_stably_on_table_under_gravity(self) -> None:
        self.arm.set_configuration_deg(self.cfg.simulation.initial_angles_deg)
        initial = {name: self.objects.get_pose(name).position_m for name in self.cfg.objects}
        for _ in range(500):  # 1.0 s under gravity
            mujoco.mj_step(self.model, self.data)

        for name, init_pos in initial.items():
            pose = self.objects.get_pose(name)
            contacts = self.objects.get_contacts(name)
            self.assertTrue(contacts.support_contact, msg=f"{name} lost table contact")
            self.assertLess(pose.speed_m_s, 0.01)
            self.assertAlmostEqual(float(pose.position_m[2]), float(init_pos[2]), delta=0.002)

    def test_grasp_verifier_distinguishes_closed_empty_and_dropped(self) -> None:
        self.arm.set_configuration_deg(self.cfg.simulation.initial_angles_deg)
        self.gripper.close(duration_s=0.3)
        init_z = float(self.objects.get_pose("part_block").position_m[2])

        res_empty = self.grasp_verifier.verify(
            "part_block", initial_object_z_m=init_z, expect_lifted=True, previously_grasped=False
        )
        self.assertEqual(res_empty.state, GraspState.GRIPPER_CLOSED_EMPTY)
        self.assertFalse(res_empty.is_grasped)

        res_dropped = self.grasp_verifier.verify(
            "part_block", initial_object_z_m=init_z, expect_lifted=True, previously_grasped=True
        )
        self.assertEqual(res_dropped.state, GraspState.OBJECT_DROPPED)
        self.assertFalse(res_dropped.is_grasped)

    def test_placement_verifier_distinguishes_success_failed_and_uncertain(self) -> None:
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)

        pos = self.objects.get_pose("part_block").position_m
        ok_res = self.place_verifier.verify("part_block", (float(pos[0]), float(pos[1])))
        self.assertEqual(ok_res.outcome, PlacementOutcome.PLACEMENT_SUCCESS)

        wrong_res = self.place_verifier.verify("part_block", (0.80, -0.30))
        self.assertEqual(wrong_res.outcome, PlacementOutcome.PLACEMENT_FAILED)

        # Inject velocity to verify UNCERTAIN when object has not settled.
        d_adr = self.objects._dof_adrs["part_block"]
        self.data.qvel[d_adr] = 0.25
        uncertain_res = self.place_verifier.verify("part_block", (float(pos[0]), float(pos[1])))
        self.assertEqual(uncertain_res.outcome, PlacementOutcome.PLACEMENT_UNCERTAIN)


if __name__ == "__main__":
    unittest.main()
