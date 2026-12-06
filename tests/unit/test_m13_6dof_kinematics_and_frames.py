"""Unit tests for M13 6-DOF kinematics, wrist singularities, and 5-frame SE(3) tree."""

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
    ForwardKinematics,
    PoseInverseKinematicsSolver,
    desired_vertical_gripper_rotation,
    load_model,
)
from manipulation.config import load_yaml_mapping  # noqa: E402
from perception import (  # noqa: E402
    FRAME_NAMES,
    InspectionFrameTree,
    TransformSE3,
    pose_error_between,
    yaw_to_rotation_matrix,
)


class M13KinematicsAndFramesTests(unittest.TestCase):
    """Validate 6-DOF FK/IK accuracy, wrist singularity behavior, and 5-frame transforms."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_yaml_mapping(_ROOT_DIR / "config" / "fixture_m13.yaml")
        arm_cfg = cls.cfg["arm_6dof"]
        cls.model, _ = load_model(_ROOT_DIR / arm_cfg["model"]["path"])
        cls.fk = ForwardKinematics(
            cls.model,
            arm_cfg["model"]["end_effector_site"],
            tuple(arm_cfg["model"]["joints"]),
        )
        cls.ik = PoseInverseKinematicsSolver(
            cls.fk,
            damping=float(cls.cfg["ik"]["damping"]),
            position_tolerance_m=float(cls.cfg["ik"]["tolerance_m"]),
            orientation_tolerance_deg=float(cls.cfg["ik"]["orientation_tolerance_deg"]),
            max_iterations=int(cls.cfg["ik"]["max_iterations"]),
            max_step_rad=float(cls.cfg["ik"]["max_step_rad"]),
        )

    def test_config_flow_lists_parsed(self) -> None:
        self.assertEqual(self.cfg["fixture"]["center_xy_m"], [0.48, 0.24])
        self.assertEqual(self.cfg["fixture"]["swept_clearances_mm"], [5.0, 2.0, 1.0, 0.5])
        self.assertEqual(len(self.cfg["arm_6dof"]["initial_angles_deg"]), 6)

    def test_6dof_forward_kinematics_vertical_tool_orientation(self) -> None:
        q_zero_yaw = np.radians([0.0, -35.0, 65.0, 0.0, 60.0, 0.0])
        _, rot0 = self.fk.evaluate_pose(q_zero_yaw)
        np.testing.assert_allclose(rot0, desired_vertical_gripper_rotation(0.0), atol=1e-12)

        q_rot_yaw = np.radians([45.0, -35.0, 65.0, 0.0, 60.0, -45.0])
        _, rot_rot = self.fk.evaluate_pose(q_rot_yaw)
        np.testing.assert_allclose(rot_rot, desired_vertical_gripper_rotation(math.radians(90.0)), atol=1e-12)

    def test_6dof_pose_ik_converges_across_table_and_fixture_yaws(self) -> None:
        test_poses = [
            (np.array([0.46, -0.10, 0.374]), 0.0),
            (np.array([0.46, -0.10, 0.374]), 90.0),
            (np.array([0.40, -0.18, 0.374]), -120.0),
            (np.array([0.55, 0.05, 0.374]), 45.0),
            (np.array([0.48, 0.24, 0.374]), 0.0),
            (np.array([0.48, 0.24, 0.374]), -60.0),
        ]
        for target_xyz, yaw_deg in test_poses:
            target_rot = desired_vertical_gripper_rotation(math.radians(yaw_deg))
            res = self.ik.solve(target_xyz, target_rot)
            self.assertTrue(
                res.converged,
                f"6-DOF Pose IK failed at xyz={target_xyz.tolist()}, yaw={yaw_deg}: "
                f"pos={res.position_error_m*1000:.3f}mm ori={res.orientation_error_deg:.3f}deg",
            )
            self.assertLessEqual(res.position_error_m, 0.0005)
            self.assertLessEqual(res.orientation_error_deg, 0.5)
            self.assertGreater(res.min_singular_value, 0.05)

    def test_6dof_pose_ik_rejects_unreachable_target(self) -> None:
        far_target = np.array([2.0, 0.0, 0.374])
        res = self.ik.solve(far_target, desired_vertical_gripper_rotation(0.0))
        self.assertFalse(res.converged)
        self.assertGreater(res.position_error_m, 0.5)

    def test_wrist_singularity_detection(self) -> None:
        # At wrist_pitch_joint = 0, wrist_roll (1,0,0) and wrist_yaw (1,0,0) are collinear.
        q_singular = np.radians([0.0, -25.0, 60.0, 0.0, 0.0, 0.0])
        self.fk.evaluate_pose(q_singular, self.fk._scratch_data)
        jac_sing = self.fk.compute_pose_jacobian(self.fk._scratch_data)
        sv_sing = float(np.min(np.linalg.svd(jac_sing, compute_uv=False)))
        self.assertLess(sv_sing, 1e-4)

        # Moving wrist_pitch away from 0 restores full 6-DOF rank.
        q_regular = np.radians([0.0, -35.0, 65.0, 0.0, 60.0, 0.0])
        self.fk.evaluate_pose(q_regular, self.fk._scratch_data)
        jac_reg = self.fk.compute_pose_jacobian(self.fk._scratch_data)
        sv_reg = float(np.min(np.linalg.svd(jac_reg, compute_uv=False)))
        self.assertGreater(sv_reg, 0.1)

    def test_five_frame_tree_from_mujoco_and_marker_roundtrip(self) -> None:
        self.assertEqual(
            FRAME_NAMES,
            ("robot_base", "camera", "fixture", "component", "reference_marker"),
        )
        data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, data)

        tree = InspectionFrameTree.from_mujoco(self.model, data)
        np.testing.assert_allclose(tree.T_world_fixture.translation_m, [0.48, 0.24, 0.35], atol=1e-6)
        T_world_marker = tree.T_world_base @ tree.T_base_marker
        np.testing.assert_allclose(T_world_marker.translation_m, [0.37, 0.24, 0.351], atol=1e-6)

        # Round-trip T_base_fixture from camera->marker chain matches direct T_base_fixture.
        T_camera_marker = tree.T_base_camera.inverse() @ tree.T_base_marker
        resolved_fixture = tree.fixture_from_camera_marker(T_camera_marker)
        t_err, r_err, y_err = pose_error_between(resolved_fixture, tree.T_base_fixture)
        self.assertLess(t_err, 1e-9)
        self.assertLess(r_err, 1e-9)
        self.assertLess(abs(y_err), 1e-9)

        # Check frame-mismatch safety and pose_error_between.
        a = TransformSE3.from_xyz_yaw("fixture", "component", [0.002, -0.001, 0.016], math.radians(3.0))
        b = TransformSE3.from_xyz_yaw("fixture", "component", [0.0, 0.0, 0.016], 0.0)
        trans_err, rot_err, signed_yaw = pose_error_between(a, b)
        self.assertAlmostEqual(trans_err, math.hypot(0.002, 0.001), places=6)
        self.assertAlmostEqual(rot_err, 3.0, places=5)
        self.assertAlmostEqual(signed_yaw, 3.0, places=5)

        with self.assertRaises(ValueError):
            _ = tree.T_base_camera @ TransformSE3.from_xyz_rot("wrong", "fixture", [0, 0, 0], yaw_to_rotation_matrix(0.0))


if __name__ == "__main__":
    unittest.main()
