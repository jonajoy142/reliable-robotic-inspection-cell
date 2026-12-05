"""Unit tests for Milestone 6 camera calibration, transforms, depth math, and localiser logic."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

_ROOT_DIR = Path(__file__).resolve().parents[2]
_SRC_DIR = _ROOT_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import load_model, load_simulation_config  # noqa: E402
from perception import (  # noqa: E402
    CameraExtrinsics,
    CameraIntrinsics,
    GeometricLocaliser,
    LocalisationStatus,
    RGBDFrame,
    backproject_pixel,
    backproject_pixels,
    backproject_to_world,
    depth_to_colormap,
    generate_point_cloud,
    get_clip_planes_m,
    load_perception_config,
    ndc_to_metric_depth,
    sanitize_metric_depth,
)


class TestPerceptionMath(unittest.TestCase):
    """Pure math, calibration, depth conversion, and localiser edge-case tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.sim_cfg = load_simulation_config()
        cls.perc_cfg = load_perception_config()
        cls.model, cls.data = load_model(cls.sim_cfg.model.path)
        mujoco.mj_forward(cls.model, cls.data)

    def test_perception_config_loaded(self) -> None:
        self.assertEqual(self.perc_cfg.camera_name, "overhead_rgbd_camera")
        self.assertEqual((self.perc_cfg.width, self.perc_cfg.height), (1280, 960))
        self.assertGreater(self.perc_cfg.depth_max_m, self.perc_cfg.depth_min_m)
        self.assertEqual(len(self.perc_cfg.observe_arm_angles_deg), 3)

    def test_intrinsics_matrix_and_fov(self) -> None:
        intr = CameraIntrinsics.from_fovy(width=640, height=480, fovy_deg=52.0)
        expected_fy = 0.5 * 480.0 / math.tan(math.radians(52.0) / 2.0)
        self.assertAlmostEqual(intr.fy, expected_fy, places=6)
        self.assertAlmostEqual(intr.fx, expected_fy, places=6)
        self.assertAlmostEqual(intr.cx, 319.5, places=6)
        self.assertAlmostEqual(intr.cy, 239.5, places=6)
        K = intr.matrix
        self.assertEqual(K.shape, (3, 3))
        self.assertAlmostEqual(K[0, 0], intr.fx)
        self.assertAlmostEqual(K[1, 1], intr.fy)
        self.assertAlmostEqual(K[0, 2], intr.cx)
        self.assertAlmostEqual(K[1, 2], intr.cy)
        self.assertGreater(intr.fovx_deg, intr.fovy_deg)

    def test_intrinsics_from_mujoco_matches_xml(self) -> None:
        intr = CameraIntrinsics.from_mujoco(
            self.model,
            self.perc_cfg.camera_name,
            self.perc_cfg.width,
            self.perc_cfg.height,
        )
        self.assertAlmostEqual(intr.fovy_deg, 52.0, places=4)

    def test_extrinsics_orthogonality_and_optical_convention(self) -> None:
        extr = CameraExtrinsics.from_mujoco(self.model, self.data, self.perc_cfg.camera_name)
        R = extr.T_world_camera[:3, :3]
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-7)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=7)
        np.testing.assert_allclose(
            extr.T_world_camera @ extr.T_camera_world,
            np.eye(4),
            atol=1e-7,
        )

        # Camera is at (0.55, 0.0, 1.45) looking straight down (-Z_world); +Z_cam maps to -Z_world.
        p_world = extr.camera_to_world(np.array([0.0, 0.0, 1.10]))
        np.testing.assert_allclose(p_world, np.array([0.55, 0.0, 0.35]), atol=1e-6)
        np.testing.assert_allclose(
            extr.world_to_camera(p_world),
            np.array([0.0, 0.0, 1.10]),
            atol=1e-6,
        )

    def test_ndc_to_metric_depth_and_sanitize(self) -> None:
        near_m, far_m = get_clip_planes_m(self.model)
        self.assertGreater(far_m, near_m)

        # Reversed-Z check at analytical depth z = 1.10 m -> ndc = (f * n) / (z * (f - n)) - n/(f-n)?
        # Exact inverse of z_rev = n*f / (n + ndc * (f - n)) => ndc = (n*f/z - n)/(f - n).
        z_true = 1.10
        ndc = (near_m * far_m / z_true - near_m) / (far_m - near_m)
        z_rec = ndc_to_metric_depth(np.array([ndc]), near_m, far_m, reversed_z=True)
        self.assertAlmostEqual(float(z_rec[0]), z_true, places=5)

        raw = np.array([[0.05, 1.10], [np.nan, 4.50]], dtype=np.float32)
        clean, mask = sanitize_metric_depth(raw, min_depth_m=0.10, max_depth_m=3.00)
        self.assertFalse(bool(mask[0, 0]))
        self.assertTrue(bool(mask[0, 1]))
        self.assertFalse(bool(mask[1, 0]))
        self.assertFalse(bool(mask[1, 1]))
        self.assertAlmostEqual(float(clean[0, 1]), 1.10, places=5)
        self.assertTrue(np.isnan(clean[1, 0]))

        cmap = depth_to_colormap(raw, min_depth_m=0.8, max_depth_m=1.6)
        self.assertEqual(cmap.shape, (2, 2, 3))
        self.assertEqual(cmap.dtype, np.uint8)
        self.assertEqual(int(cmap[1, 0].sum()), 0)

    def test_backprojection_single_batch_and_invalid(self) -> None:
        intr = CameraIntrinsics.from_fovy(640, 480, 52.0)
        extr = CameraExtrinsics.from_mujoco(self.model, self.data, self.perc_cfg.camera_name)

        p_center = backproject_pixel(intr.cx, intr.cy, 1.10, intr)
        np.testing.assert_allclose(p_center, [0.0, 0.0, 1.10], atol=1e-7)

        uv = np.array([[intr.cx, intr.cy], [intr.cx + intr.fx * 0.1, intr.cy], [-1.0, 10.0]])
        depths = np.array([1.10, 2.00, 1.10])
        pts_cam, valid = backproject_pixels(uv, depths, intr)
        self.assertEqual(list(valid), [True, True, False])
        np.testing.assert_allclose(pts_cam[0], [0.0, 0.0, 1.10], atol=1e-6)
        np.testing.assert_allclose(pts_cam[1], [0.2, 0.0, 2.00], atol=1e-6)

        pts_world, valid_w = backproject_to_world(uv, depths, intr, extr)
        self.assertEqual(list(valid_w), [True, True, False])
        np.testing.assert_allclose(pts_world[0], [0.55, 0.0, 0.35], atol=1e-6)

        with self.assertRaises(ValueError):
            backproject_pixel(100.0, 100.0, 0.0, intr)

    def test_synthetic_point_cloud_generation(self) -> None:
        intr = CameraIntrinsics.from_fovy(20, 10, 52.0)
        rgb = np.full((10, 20, 3), 120, dtype=np.uint8)
        depth = np.full((10, 20), 1.2, dtype=np.float32)
        depth[0, 0] = 0.0  # invalid pixel excluded

        cloud = generate_point_cloud(rgb, depth, intr, stride=1, min_depth_m=0.1, max_depth_m=3.0)
        self.assertEqual(cloud.num_points, 10 * 20 - 1)
        self.assertEqual(cloud.frame_id, "camera_optical_frame")

        cloud_strided = generate_point_cloud(
            rgb, depth, intr, stride=2, min_depth_m=0.1, max_depth_m=3.0
        )
        # pixel (0,0) had invalid depth so (5*10 - 1) valid samples
        self.assertEqual(cloud_strided.num_points, 49)

    def test_localiser_failure_modes_on_synthetic_frames(self) -> None:
        intr = CameraIntrinsics.from_mujoco(
            self.model, self.perc_cfg.camera_name, self.perc_cfg.width, self.perc_cfg.height
        )
        extr = CameraExtrinsics.from_mujoco(self.model, self.data, self.perc_cfg.camera_name)
        localiser = GeometricLocaliser(self.model, self.perc_cfg)
        gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "part_block_geom")

        h, w = self.perc_cfg.height, self.perc_cfg.width
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        depth = np.full((h, w), 1.05, dtype=np.float32)
        seg = np.full((h, w, 2), -1, dtype=np.int32)
        valid_mask = np.ones((h, w), dtype=bool)

        # 1. OUT_OF_VIEW
        frame_oov = RGBDFrame(rgb, depth, valid_mask, seg, intr, extr)
        res_oov = localiser.localise_geom(frame_oov, "part_block", "part_block_geom")
        self.assertEqual(res_oov.status, LocalisationStatus.OUT_OF_VIEW)
        self.assertFalse(res_oov.valid)

        # 2. INVALID_DEPTH
        seg[200:240, 300:340, 0] = gid
        seg[200:240, 300:340, 1] = int(mujoco.mjtObj.mjOBJ_GEOM)
        bad_mask = np.zeros((h, w), dtype=bool)
        frame_inv = RGBDFrame(rgb, depth, bad_mask, seg, intr, extr)
        res_inv = localiser.localise_geom(frame_inv, "part_block", "part_block_geom")
        self.assertEqual(res_inv.status, LocalisationStatus.INVALID_DEPTH)

        # 3. OCCLUDED_OR_PARTIAL (< min_object_pixels)
        seg_small = np.full((h, w, 2), -1, dtype=np.int32)
        seg_small[200:202, 300:303, 0] = gid
        seg_small[200:202, 300:303, 1] = int(mujoco.mjtObj.mjOBJ_GEOM)
        frame_occ = RGBDFrame(rgb, depth, valid_mask, seg_small, intr, extr)
        res_occ = localiser.localise_geom(frame_occ, "part_block", "part_block_geom")
        self.assertEqual(res_occ.status, LocalisationStatus.OCCLUDED_OR_PARTIAL)

        # 4. DEPTH_DISCONTINUITY
        depth_split = depth.copy()
        depth_split[200:220, 300:340] = 0.80
        depth_split[220:240, 300:340] = 1.40
        frame_disc = RGBDFrame(rgb, depth_split, valid_mask, seg, intr, extr)
        res_disc = localiser.localise_geom(frame_disc, "part_block", "part_block_geom")
        self.assertEqual(res_disc.status, LocalisationStatus.DEPTH_DISCONTINUITY)

        # 5. Missing segmentation raises ValueError
        frame_noseg = RGBDFrame(rgb, depth, valid_mask, None, intr, extr)
        with self.assertRaises(ValueError):
            localiser.localise_geom(frame_noseg, "part_block", "part_block_geom")


if __name__ == "__main__":
    unittest.main()
