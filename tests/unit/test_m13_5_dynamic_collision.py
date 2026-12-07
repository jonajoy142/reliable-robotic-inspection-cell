"""Regression tests for M13.5 dynamic obstacle and held-part collision checking."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

_ROOT_DIR = Path(__file__).resolve().parents[2]
_SRC_DIR = _ROOT_DIR / "src"
for _p in (_SRC_DIR, _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from manipulation import (  # noqa: E402
    CollisionChecker,
    ForwardKinematics,
    GripperController,
    InverseKinematicsSolver,
    ObjectManager,
    PickAndPlaceExecutor,
    PoseInverseKinematicsSolver,
    RobotController,
    desired_tilted_gripper_rotation,
    load_model,
    load_simulation_config,
)
from perception import set_body_free_pose  # noqa: E402


class TestM135DynamicCollisionChecking(unittest.TestCase):
    """Verify dynamic obstacle, carried-part, and vertical placement validity."""

    def _build_6dof_cell(self):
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
        arm.set_configuration_deg(cfg.simulation.initial_angles_deg)
        grip.set_configuration_width_m(cfg.gripper.open_width_m)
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
            check_dynamic_obstacles=True,
        )
        return cfg, model, data, fk, pose_ik, cc, objs, executor

    def test_dynamic_obstacle_detected_without_mutating_live_data(self) -> None:
        _, model, data, _, pose_ik, cc, objs, _ = self._build_6dof_cell()
        set_body_free_pose(model, data, "part_block", (0.270, 0.305, 0.375), 0.0)
        mujoco.mj_forward(model, data)

        live_qpos_before = data.qpos.copy()
        part_pos_before = objs.get_pose("part_block").position_m.copy()

        # Gripper descending to (0.270, 0.335, 0.393) overlaps part_block in the adjacent slot.
        rot = desired_tilted_gripper_rotation(0.0, 0.0)
        sol = pose_ik.solve([0.270, 0.335, 0.393], rot)
        self.assertTrue(sol.converged)

        static_rep = cc.check_configuration(sol.joint_angles_rad, finger_width_m=0.056)
        self.assertTrue(static_rep.is_collision_free)

        dyn_rep = cc.check_configuration(
            sol.joint_angles_rad,
            finger_width_m=0.056,
            reference_data=data,
            obstacle_geoms=frozenset({"part_block_geom"}),
        )
        self.assertFalse(dyn_rep.is_collision_free)
        self.assertIn("part_block_geom", dyn_rep.summary)

        np.testing.assert_allclose(data.qpos, live_qpos_before, atol=1e-12)
        np.testing.assert_allclose(objs.get_pose("part_block").position_m, part_pos_before, atol=1e-12)

    def test_carried_geom_detects_placed_part_and_bin_wall_collision(self) -> None:
        _, model, data, fk, pose_ik, cc, _, _ = self._build_6dof_cell()
        set_body_free_pose(model, data, "part_block", (0.450, 0.365, 0.375), 0.0)
        set_body_free_pose(model, data, "part_block_2", (0.500, 0.000, 0.375), 0.0)
        mujoco.mj_forward(model, data)

        # Simulate holding part_block_2 rigidly in the live tool frame before moving into the bin.
        rot_hold = desired_tilted_gripper_rotation(0.0, 0.0)
        sol_hold = pose_ik.solve([0.500, 0.000, 0.393], rot_hold)
        self.assertTrue(sol_hold.converged)
        for idx, name in enumerate(fk.joint_names):
            jid = model.joint(name).id
            data.qpos[model.jnt_qposadr[jid]] = sol_hold.joint_angles_rad[idx]
        mujoco.mj_forward(model, data)

        # Lowering toward (0.450, 0.330, 0.393) causes held part_block_2 to hit part_block at y=0.365.
        sol_place = pose_ik.solve([0.450, 0.330, 0.393], desired_tilted_gripper_rotation(0.0, 0.0))
        self.assertTrue(sol_place.converged)
        rep_obs = cc.check_configuration(
            sol_place.joint_angles_rad,
            finger_width_m=0.040,
            reference_data=data,
            obstacle_geoms=frozenset({"part_block_geom"}),
            carried_geom="part_block_2_geom",
        )
        self.assertFalse(rep_obs.is_collision_free)
        obs_pairs = {
            frozenset((c.geom1, c.geom2))
            for c in rep_obs.robot_table_collisions + rep_obs.other_contacts
        }
        self.assertIn(frozenset({"part_block_2_geom", "part_block_geom"}), obs_pairs)

        # Descending too close to pass_bin_right (x=0.335) flags carried block hitting the wall.
        sol_wall = pose_ik.solve([0.320, 0.305, 0.393], desired_tilted_gripper_rotation(math.pi / 2.0, 0.0))
        self.assertTrue(sol_wall.converged)
        rep_wall = cc.check_configuration(
            sol_wall.joint_angles_rad,
            finger_width_m=0.040,
            reference_data=data,
            obstacle_geoms=frozenset(),
            carried_geom="part_block_2_geom",
        )
        self.assertFalse(rep_wall.is_collision_free)
        wall_pairs = {
            frozenset((c.geom1, c.geom2))
            for c in rep_wall.robot_table_collisions + rep_wall.other_contacts
        }
        self.assertIn(frozenset({"part_block_2_geom", "pass_bin_right"}), wall_pairs)

    def test_crowded_bin_placement_prefers_zero_tilt_yaw_and_microshift(self) -> None:
        _, model, data, fk, pose_ik, _, _, executor = self._build_6dof_cell()
        # Reproduce exact crowded-bin geometry from sorting seed=7 det_04_block.
        set_body_free_pose(model, data, "part_block", (0.2619, 0.3570, 0.375), 0.0)
        set_body_free_pose(model, data, "part_small_block_2", (0.2768, 0.2499, 0.368), 0.0)
        sol_hold = pose_ik.solve([0.450, 0.000, 0.393], desired_tilted_gripper_rotation(0.0, 0.0))
        self.assertTrue(sol_hold.converged)
        for idx, name in enumerate(fk.joint_names):
            jid = model.joint(name).id
            data.qpos[model.jnt_qposadr[jid]] = sol_hold.joint_angles_rad[idx]
        set_body_free_pose(model, data, "part_block_2", (0.450, 0.000, 0.375), 0.0)
        mujoco.mj_forward(model, data)

        resolved = executor._resolve_collision_free_placement(
            primary_xy=(0.270, 0.305),
            base_place_z=0.393,
            transport_z=0.510,
            holding_width_m=0.0385,
            alternate_destinations_xy=(),
            obstacle_geoms=frozenset({"part_block_geom", "part_small_block_2_geom"}),
            carried_geom="part_block_2_geom",
            release_width_m=0.056,
        )
        self.assertIsNotNone(resolved)
        slot_xy, place_z, chosen_yaw = resolved
        self.assertTrue(slot_xy != (0.270, 0.305) or chosen_yaw is not None)

        # Must achieve strict 0.0 deg vertical wrist tilt rather than settling for a tilted drop.
        ok, _, msg, tilt_deg = executor._solve_valid_ee_target(
            [slot_xy[0], slot_xy[1], place_z],
            check_collisions=True,
            finger_width_m=0.0385,
            obstacle_geoms=frozenset({"part_block_geom", "part_small_block_2_geom"}),
            carried_geom="part_block_2_geom",
            forced_yaw_rad=chosen_yaw,
            max_tilt_deg=0.0,
        )
        self.assertTrue(ok, msg)
        self.assertEqual(tilt_deg, 0.0)

    def test_pose_ik_close_range_arm_fallback(self) -> None:
        _, _, _, _, pose_ik, _, _, _ = self._build_6dof_cell()
        res = pose_ik.solve([0.240, -0.020, 0.420], desired_tilted_gripper_rotation(0.0, 0.0))
        self.assertTrue(res.converged, res.reason)
        self.assertLessEqual(res.position_error_m, 0.004)


if __name__ == "__main__":
    unittest.main()
