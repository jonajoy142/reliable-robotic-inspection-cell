"""Integration tests for real MuJoCo RGB-D rendering, point clouds, and geometric localisation."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

_ROOT_DIR = Path(__file__).resolve().parents[2]
_SRC_DIR = _ROOT_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import (  # noqa: E402
    ForwardKinematics,
    GripperController,
    ObjectManager,
    RobotController,
    load_model,
    load_simulation_config,
)
from perception import (  # noqa: E402
    GeometricLocaliser,
    LocalisationStatus,
    RGBDCamera,
    generate_point_cloud,
    load_perception_config,
)


class TestRGBDRenderingAndLocalisation(unittest.TestCase):
    """Tests exercising real MuJoCo offscreen RGB, depth, segmentation, and localisation."""

    def setUp(self) -> None:
        self.sim_cfg = load_simulation_config()
        self.perc_cfg = load_perception_config()
        self.model, self.data = load_model(self.sim_cfg.model.path)
        fk = ForwardKinematics(
            self.model, self.sim_cfg.model.end_effector_site, self.sim_cfg.model.joints
        )
        self.arm = RobotController(
            self.model,
            self.data,
            fk,
            self.sim_cfg.model.actuators,
            self.sim_cfg.controller,
        )
        self.gripper = GripperController(self.model, self.data, self.sim_cfg.gripper)
        self.objects = ObjectManager(
            self.model,
            self.data,
            self.sim_cfg.objects,
            finger_pad_geoms=self.sim_cfg.gripper.finger_pad_geoms,
            support_geom=self.sim_cfg.pick_and_place.support_geom,
        )
        self.arm.set_configuration_deg(self.perc_cfg.observe_arm_angles_deg)
        self.gripper.set_configuration_width_m(self.sim_cfg.gripper.open_width_m)
        mujoco.mj_forward(self.model, self.data)

    def test_rgb_depth_segmentation_and_point_cloud_render(self) -> None:
        with RGBDCamera(self.model, self.perc_cfg) as camera:
            frame = camera.capture_rgbd(self.data, include_segmentation=True)

        self.assertEqual(frame.rgb.shape, (self.perc_cfg.height, self.perc_cfg.width, 3))
        self.assertEqual(frame.rgb.dtype, np.uint8)
        self.assertGreater(float(frame.rgb.std()), 10.0)

        self.assertEqual(frame.depth_m.shape, (self.perc_cfg.height, self.perc_cfg.width))
        self.assertGreater(float(frame.valid_mask.mean()), 0.90)

        # Camera is at z=1.45 looking down at table_top z=0.35 -> expected ~1.10 m at center.
        center_depth = float(
            frame.depth_m[self.perc_cfg.height // 2, self.perc_cfg.width // 2]
        )
        self.assertAlmostEqual(center_depth, 1.10, delta=0.05)

        cloud = generate_point_cloud(
            rgb=frame.rgb,
            depth_m=frame.depth_m,
            intrinsics=frame.intrinsics,
            extrinsics=frame.extrinsics,
            stride=self.perc_cfg.point_cloud_stride,
            min_depth_m=self.perc_cfg.depth_min_m,
            max_depth_m=self.perc_cfg.depth_max_m,
        )
        self.assertEqual(cloud.frame_id, "world")
        self.assertGreater(cloud.num_points, 50_000)
        self.assertGreaterEqual(float(cloud.points_xyz[:, 2].min()), -0.05)
        self.assertGreaterEqual(float(cloud.points_xyz[:, 2].max()), 0.39)
        table_roi = (
            (cloud.points_xyz[:, 0] >= 0.25)
            & (cloud.points_xyz[:, 0] <= 0.85)
            & (cloud.points_xyz[:, 1] >= -0.35)
            & (cloud.points_xyz[:, 1] <= 0.35)
        )
        self.assertTrue(np.any(table_roi))
        self.assertAlmostEqual(
            float(np.median(cloud.points_xyz[table_roi, 2])),
            0.35,
            delta=0.03,
        )

    def test_geometric_localisation_accuracy_for_all_objects(self) -> None:
        localiser = GeometricLocaliser(self.model, self.perc_cfg)
        with RGBDCamera(self.model, self.perc_cfg) as camera:
            frame = camera.capture_rgbd(self.data, include_segmentation=True)

        for name, spec in self.sim_cfg.objects.items():
            gt = self.objects.get_pose(name).position_m
            res = localiser.localise_geom(
                frame=frame,
                object_name=name,
                geom_name=spec.geom_name,
                ground_truth_world_m=gt,
            )
            self.assertEqual(res.status, LocalisationStatus.VALID, msg=f"{name}: {res.reason}")
            self.assertTrue(res.valid)
            self.assertGreaterEqual(res.valid_depth_count, self.perc_cfg.min_object_pixels)
            assert res.localisation_error_m is not None
            self.assertLess(
                res.localisation_error_m,
                0.015,
                msg=f"{name} localisation error too high: {res.localisation_error_m:.4f} m",
            )

    def test_rendered_out_of_view_detection(self) -> None:
        localiser = GeometricLocaliser(self.model, self.perc_cfg)
        self.objects.set_initial_pose("part_block", [3.0, 3.0, 0.375])
        mujoco.mj_forward(self.model, self.data)

        with RGBDCamera(self.model, self.perc_cfg) as camera:
            frame = camera.capture_rgbd(self.data, include_segmentation=True)

        res = localiser.localise_geom(
            frame=frame,
            object_name="part_block",
            geom_name=self.sim_cfg.objects["part_block"].geom_name,
        )
        self.assertEqual(res.status, LocalisationStatus.OUT_OF_VIEW)
        self.assertFalse(res.valid)


if __name__ == "__main__":
    unittest.main()
