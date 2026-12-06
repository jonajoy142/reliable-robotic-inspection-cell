"""Camera-only RGB-D pose estimation for machined bracket and reference marker (M13)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from perception.back_projection import backproject_to_world
from perception.camera import RGBDFrame
from perception.frames import TransformSE3, yaw_to_rotation_matrix


@dataclass(frozen=True)
class BracketPoseEstimate:
    """RGB-D pose estimate of ``machined_bracket`` in world coordinates."""

    found: bool
    position_world_m: np.ndarray | None
    yaw_rad: float | None
    datum_detected: bool
    pixel_count: int
    datum_pixel_count: int
    reason: str


@dataclass(frozen=True)
class MarkerPoseEstimate:
    """RGB-D pose estimate of ``reference_marker`` in world and camera frames."""

    found: bool
    position_world_m: np.ndarray | None
    yaw_rad: float | None
    T_camera_marker: TransformSE3 | None
    pixel_count: int
    reason: str


def _mask_pixels_to_world(
    mask: np.ndarray,
    frame: RGBDFrame,
) -> np.ndarray:
    """Back-project boolean mask pixels with finite depth into world XYZ (m)."""
    vs, us = np.nonzero(mask)
    if us.size == 0:
        return np.zeros((0, 3), dtype=float)
    uv = np.column_stack((us.astype(float), vs.astype(float)))
    depths = frame.depth_m[vs, us]
    pts_world, _ = backproject_to_world(uv, depths, frame.intrinsics, frame.extrinsics)
    return pts_world


def _principal_xy_axis(points_xy: np.ndarray) -> np.ndarray:
    """Return unit major-axis direction vector in XY via 2D PCA."""
    centered = points_xy - np.mean(points_xy, axis=0)
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))].astype(float)
    norm = float(np.linalg.norm(axis))
    return axis / norm if norm > 1e-12 else np.array([1.0, 0.0], dtype=float)


class BracketLocaliser:
    """Estimates bracket and fiducial marker 4-DOF poses strictly from RGB-D images.

    No simulator ground-truth poses or segmentation IDs are consulted.
    """

    def __init__(
        self,
        table_surface_z_m: float = 0.350,
        bracket_half_height_m: float = 0.016,
        key_center_bias_m: float = 0.004,
    ) -> None:
        self.table_surface_z_m = float(table_surface_z_m)
        self.bracket_half_height_m = float(bracket_half_height_m)
        self.key_center_bias_m = float(key_center_bias_m)

    def estimate_bracket_pose(
        self,
        frame: RGBDFrame,
        min_pixels: int = 40,
    ) -> BracketPoseEstimate:
        """Estimate upright bracket ``[x, y, z, yaw_rad]`` from RGB and depth."""
        rgb = frame.rgb.astype(np.int16)
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        valid = frame.valid_mask & np.isfinite(frame.depth_m) & (frame.depth_m > 0.1)

        copper_mask = (
            valid
            & (r >= 95)
            & ((r - b) >= 45)
            & ((r - g) >= 20)
            & ((g - b) >= 10)
        )
        copper_pts = _mask_pixels_to_world(copper_mask, frame)
        z_min_bracket = self.table_surface_z_m + 0.012
        z_max_bracket = self.table_surface_z_m + 0.055
        if copper_pts.shape[0] > 0:
            height_keep = (copper_pts[:, 2] >= z_min_bracket) & (copper_pts[:, 2] <= z_max_bracket)
            copper_pts = copper_pts[height_keep]

        if copper_pts.shape[0] < min_pixels:
            return BracketPoseEstimate(
                found=False,
                position_world_m=None,
                yaw_rad=None,
                datum_detected=False,
                pixel_count=int(copper_pts.shape[0]),
                datum_pixel_count=0,
                reason=f"Insufficient copper pixels at bracket height ({copper_pts.shape[0]} < {min_pixels})",
            )

        # Isolate points around the bracket's top surface to avoid side-wall bias.
        z_top = float(np.percentile(copper_pts[:, 2], 95))
        top_pts = copper_pts[copper_pts[:, 2] >= (z_top - 0.006)]
        if top_pts.shape[0] < 25:
            top_pts = copper_pts
        body_xy = np.median(top_pts[:, :2], axis=0)

        # Detect blue directional datum dot on the +X key top near copper centroid.
        datum_mask = (
            valid
            & (b >= 90)
            & ((b - r) >= 40)
            & ((b - g) >= 15)
        )
        datum_pts = _mask_pixels_to_world(datum_mask, frame)
        if datum_pts.shape[0] > 0:
            d_xy = np.linalg.norm(datum_pts[:, :2] - body_xy, axis=1)
            d_z = np.abs(datum_pts[:, 2] - z_top)
            datum_pts = datum_pts[(d_xy <= 0.042) & (d_z <= 0.006)]

        all_top_pts = (
            np.vstack((top_pts, datum_pts)) if datum_pts.shape[0] > 0 else top_pts
        )
        axis = _principal_xy_axis(all_top_pts[:, :2])

        datum_detected = datum_pts.shape[0] >= 3
        if datum_detected:
            datum_xy = np.median(datum_pts[:, :2], axis=0)
            if float(np.dot(axis, datum_xy - body_xy)) < 0.0:
                axis = -axis
        yaw_rad = math.atan2(float(axis[1]), float(axis[0]))

        # Project top points onto local bracket axes to remove the +X key midpoint offset.
        long_axis = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=float)
        lat_axis = np.array([-long_axis[1], long_axis[0]], dtype=float)
        mean_xy = np.mean(all_top_pts[:, :2], axis=0)
        rel_xy = all_top_pts[:, :2] - mean_xy
        u_proj = rel_xy @ long_axis
        v_proj = rel_xy @ lat_axis
        u_mid = 0.5 * (float(np.percentile(u_proj, 1.0)) + float(np.percentile(u_proj, 99.0)))
        v_mid = 0.5 * (float(np.percentile(v_proj, 2.0)) + float(np.percentile(v_proj, 98.0)))

        est_xy = mean_xy + (u_mid - self.key_center_bias_m) * long_axis + v_mid * lat_axis
        est_z = float(np.median(all_top_pts[:, 2])) - self.bracket_half_height_m
        est_xyz = np.array([float(est_xy[0]), float(est_xy[1]), est_z], dtype=float)

        return BracketPoseEstimate(
            found=True,
            position_world_m=est_xyz,
            yaw_rad=yaw_rad,
            datum_detected=datum_detected,
            pixel_count=int(copper_pts.shape[0]),
            datum_pixel_count=int(datum_pts.shape[0]),
            reason="RGB-D bracket pose estimated" if datum_detected else "Bracket estimated without datum dot",
        )

    def estimate_marker_pose(
        self,
        frame: RGBDFrame,
        min_white_pixels: int = 80,
    ) -> MarkerPoseEstimate:
        """Estimate ``reference_marker`` world XYZ/yaw and ``T_camera_marker``."""
        rgb = frame.rgb.astype(np.int16)
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
        valid = frame.valid_mask & np.isfinite(frame.depth_m) & (frame.depth_m > 0.1)

        white_mask = valid & (r >= 180) & (g >= 180) & (b >= 180) & (chroma <= 40)
        white_pts = _mask_pixels_to_world(white_mask, frame)
        z_lo = self.table_surface_z_m - 0.006
        z_hi = self.table_surface_z_m + 0.012
        if white_pts.shape[0] > 0:
            white_pts = white_pts[(white_pts[:, 2] >= z_lo) & (white_pts[:, 2] <= z_hi)]
        if white_pts.shape[0] < min_white_pixels:
            return MarkerPoseEstimate(
                found=False,
                position_world_m=None,
                yaw_rad=None,
                T_camera_marker=None,
                pixel_count=int(white_pts.shape[0]),
                reason=f"Insufficient white marker pixels ({white_pts.shape[0]} < {min_white_pixels})",
            )

        white_med = np.median(white_pts[:, :2], axis=0)
        white_pts = white_pts[np.linalg.norm(white_pts[:, :2] - white_med, axis=1) <= 0.055]

        green_mask = valid & (g >= 115) & ((g - r) >= 40) & ((g - b) >= 25)
        green_pts = _mask_pixels_to_world(green_mask, frame)
        if green_pts.shape[0] > 0:
            green_pts = green_pts[
                (green_pts[:, 2] >= z_lo)
                & (green_pts[:, 2] <= z_hi)
                & (np.linalg.norm(green_pts[:, :2] - white_med, axis=1) <= 0.050)
            ]

        if green_pts.shape[0] < 10:
            return MarkerPoseEstimate(
                found=False,
                position_world_m=None,
                yaw_rad=None,
                T_camera_marker=None,
                pixel_count=int(white_pts.shape[0]),
                reason="Green orientation pads not detected on reference marker",
            )

        # Split green pads into the two spatial clusters (larger is +X marker_dir_pad).
        g_xy = green_pts[:, :2]
        seed_a = g_xy[0]
        dist_a = np.linalg.norm(g_xy - seed_a, axis=1)
        seed_b = g_xy[int(np.argmax(dist_a))]
        for _ in range(4):
            to_a = np.linalg.norm(g_xy - seed_a, axis=1)
            to_b = np.linalg.norm(g_xy - seed_b, axis=1)
            in_a = to_a <= to_b
            if np.any(in_a):
                seed_a = np.mean(g_xy[in_a], axis=0)
            if np.any(~in_a):
                seed_b = np.mean(g_xy[~in_a], axis=0)
        in_a = np.linalg.norm(g_xy - seed_a, axis=1) <= np.linalg.norm(g_xy - seed_b, axis=1)
        dir_pad_xy = seed_a if int(np.sum(in_a)) >= int(np.sum(~in_a)) else seed_b

        plate_pts = np.vstack((white_pts, green_pts))
        plate_center_xy = 0.5 * (
            np.percentile(plate_pts[:, :2], 1.0, axis=0)
            + np.percentile(plate_pts[:, :2], 99.0, axis=0)
        )
        # Iterate center projection along estimated yaw to avoid diagonal box skew.
        direction = dir_pad_xy - plate_center_xy
        yaw_rad = math.atan2(float(direction[1]), float(direction[0]))
        x_ax = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=float)
        y_ax = np.array([-x_ax[1], x_ax[0]], dtype=float)
        rel = plate_pts[:, :2] - plate_center_xy
        u_mid = 0.5 * (float(np.percentile(rel @ x_ax, 1.0)) + float(np.percentile(rel @ x_ax, 99.0)))
        v_mid = 0.5 * (float(np.percentile(rel @ y_ax, 1.0)) + float(np.percentile(rel @ y_ax, 99.0)))
        est_xy = plate_center_xy + u_mid * x_ax + v_mid * y_ax

        refined_dir = dir_pad_xy - est_xy
        yaw_rad = math.atan2(float(refined_dir[1]), float(refined_dir[0]))
        est_z = self.table_surface_z_m + 0.001
        est_xyz = np.array([float(est_xy[0]), float(est_xy[1]), est_z], dtype=float)

        T_world_cam = TransformSE3(
            parent_frame="world",
            child_frame="camera",
            matrix=frame.extrinsics.T_world_camera,
        )
        T_world_marker = TransformSE3.from_xyz_rot(
            parent_frame="world",
            child_frame="reference_marker",
            xyz_m=est_xyz,
            rot=yaw_to_rotation_matrix(yaw_rad),
        )
        T_camera_marker = T_world_cam.inverse() @ T_world_marker
        return MarkerPoseEstimate(
            found=True,
            position_world_m=est_xyz,
            yaw_rad=yaw_rad,
            T_camera_marker=T_camera_marker,
            pixel_count=int(plate_pts.shape[0]),
            reason="RGB-D reference marker localised",
        )
