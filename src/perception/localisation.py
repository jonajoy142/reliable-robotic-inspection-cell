"""Geometric non-AI 3D object localisation from RGB-D and segmentation observations."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import mujoco
import numpy as np

from perception.back_projection import backproject_to_world
from perception.camera import RGBDFrame
from perception.camera_config import CameraConfig


class LocalisationStatus(str, Enum):
    """Validity outcomes for geometric camera-based localisation."""

    VALID = "VALID"
    OUT_OF_VIEW = "OUT_OF_VIEW"
    INVALID_DEPTH = "INVALID_DEPTH"
    OCCLUDED_OR_PARTIAL = "OCCLUDED_OR_PARTIAL"
    DEPTH_DISCONTINUITY = "DEPTH_DISCONTINUITY"


@dataclass(frozen=True)
class LocalisationResult:
    """Camera-derived 3D object position estimate and evaluation diagnostics.

    Notes
    -----
    ``estimated_center_world_m`` is computed purely from camera depth,
    segmentation pixels, and the nominal table surface height—never from
    simulator ground truth. ``ground_truth_world_m`` and
    ``localisation_error_m`` are populated only when explicitly evaluated
    against simulator ground truth.
    """

    object_name: str
    status: LocalisationStatus
    valid: bool
    pixel_count: int
    valid_depth_count: int
    estimated_surface_world_m: np.ndarray | None
    estimated_center_world_m: np.ndarray | None
    ground_truth_world_m: np.ndarray | None
    localisation_error_m: float | None
    depth_std_m: float | None
    reason: str


class GeometricLocaliser:
    """Estimates 3D world coordinates of known simulation objects without ML."""

    def __init__(
        self,
        model: mujoco.MjModel,
        config: CameraConfig,
    ) -> None:
        self.model = model
        self.config = config

    def localise_geom(
        self,
        frame: RGBDFrame,
        object_name: str,
        geom_name: str,
        ground_truth_world_m: np.ndarray | None = None,
    ) -> LocalisationResult:
        """Estimate world XYZ of ``geom_name`` using camera segmentation and depth.

        Method
        ------
        1. Select pixels belonging to ``geom_name`` in MuJoCo segmentation.
        2. Filter out invalid/clipped depths and detect depth discontinuities.
        3. Back-project valid object pixels into ``world`` coordinates.
        4. Extract top-face pixels (within 6 mm of the object's 95th-percentile Z)
           to suppress perspective side-wall bias, and estimate the volumetric
           centre Z halfway between the visible top surface and ``table_surface_z_m``.
        """
        if frame.segmentation is None:
            raise ValueError("RGBDFrame must include MuJoCo segmentation for geometric localisation")

        gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if gid == -1:
            raise ValueError(f"Geom '{geom_name}' not found in MuJoCo model")

        gt = (
            None
            if ground_truth_world_m is None
            else np.asarray(ground_truth_world_m, dtype=float).copy()
        )

        obj_mask = (
            frame.segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        ) & (frame.segmentation[:, :, 0] == gid)
        pixel_count = int(np.sum(obj_mask))

        if pixel_count == 0:
            return LocalisationResult(
                object_name=object_name,
                status=LocalisationStatus.OUT_OF_VIEW,
                valid=False,
                pixel_count=0,
                valid_depth_count=0,
                estimated_surface_world_m=None,
                estimated_center_world_m=None,
                ground_truth_world_m=gt,
                localisation_error_m=None,
                depth_std_m=None,
                reason=f"Object '{object_name}' has 0 visible pixels (out of camera view or fully occluded)",
            )

        valid_obj_mask = obj_mask & frame.valid_mask
        valid_count = int(np.sum(valid_obj_mask))
        if valid_count == 0:
            return LocalisationResult(
                object_name=object_name,
                status=LocalisationStatus.INVALID_DEPTH,
                valid=False,
                pixel_count=pixel_count,
                valid_depth_count=0,
                estimated_surface_world_m=None,
                estimated_center_world_m=None,
                ground_truth_world_m=gt,
                localisation_error_m=None,
                depth_std_m=None,
                reason=f"All {pixel_count} pixels for '{object_name}' have invalid/clipped depth",
            )

        if valid_count < self.config.min_object_pixels:
            return LocalisationResult(
                object_name=object_name,
                status=LocalisationStatus.OCCLUDED_OR_PARTIAL,
                valid=False,
                pixel_count=pixel_count,
                valid_depth_count=valid_count,
                estimated_surface_world_m=None,
                estimated_center_world_m=None,
                ground_truth_world_m=gt,
                localisation_error_m=None,
                depth_std_m=None,
                reason=(
                    f"Only {valid_count} valid pixels visible for '{object_name}' "
                    f"(< min_object_pixels={self.config.min_object_pixels}; partially occluded)"
                ),
            )

        vs, us = np.where(valid_obj_mask)
        uv = np.column_stack((us, vs))
        zs = frame.depth_m[vs, us]
        depth_std = float(np.std(zs))

        # Flag severe depth discontinuity inside a single small component mask.
        z_iqr = float(np.percentile(zs, 90) - np.percentile(zs, 10))
        if z_iqr > 0.15:
            return LocalisationResult(
                object_name=object_name,
                status=LocalisationStatus.DEPTH_DISCONTINUITY,
                valid=False,
                pixel_count=pixel_count,
                valid_depth_count=valid_count,
                estimated_surface_world_m=None,
                estimated_center_world_m=None,
                ground_truth_world_m=gt,
                localisation_error_m=None,
                depth_std_m=depth_std,
                reason=(
                    f"Depth discontinuity detected across '{object_name}' "
                    f"(10-90th percentile spread {z_iqr:.3f} m)"
                ),
            )

        pts_world, _ = backproject_to_world(
            uv, zs, frame.intrinsics, frame.extrinsics
        )
        surface_est = np.median(pts_world, axis=0)

        # Select top-surface points to avoid side-wall perspective shift in X/Y.
        z_top = float(np.percentile(pts_world[:, 2], 95))
        top_mask = pts_world[:, 2] >= (z_top - 0.006)
        top_pts = pts_world[top_mask] if np.any(top_mask) else pts_world
        top_xy = np.median(top_pts[:, :2], axis=0)

        # Estimate volumetric centre height between table surface and observed top face.
        z_table = self.config.table_surface_z_m
        z_center = 0.5 * (z_top + z_table) if z_top > z_table else float(surface_est[2])
        center_est = np.array([float(top_xy[0]), float(top_xy[1]), z_center], dtype=float)

        err = float(np.linalg.norm(center_est - gt)) if gt is not None else None
        return LocalisationResult(
            object_name=object_name,
            status=LocalisationStatus.VALID,
            valid=True,
            pixel_count=pixel_count,
            valid_depth_count=valid_count,
            estimated_surface_world_m=surface_est,
            estimated_center_world_m=center_est,
            ground_truth_world_m=gt,
            localisation_error_m=err,
            depth_std_m=depth_std,
            reason=(
                f"Localised '{object_name}' from {valid_count} pixels "
                f"(top_z={z_top:.4f} m, center={center_est.round(4).tolist()})"
            ),
        )
