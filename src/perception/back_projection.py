"""Pinhole pixel-to-3D back-projection utilities (camera and world frames).

Camera Optical Frame Convention
-------------------------------
Given pixel ``(u, v)`` (column ``u in [0, width)``, row ``v in [0, height)``)
and positive metric depth ``Z > 0`` in metres:
    X_cam = (u - cx) * Z / fx   (rightward)
    Y_cam = (v - cy) * Z / fy   (downward)
    Z_cam = Z                   (forward along optical axis)
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from perception.calibration import CameraIntrinsics
from perception.transforms import CameraExtrinsics


def backproject_pixel(
    u: float,
    v: float,
    depth_m: float,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    """Back-project a single valid pixel ``(u, v)`` with metric depth ``Z`` into camera XYZ (m)."""
    if not (0.0 <= float(u) < intrinsics.width and 0.0 <= float(v) < intrinsics.height):
        raise ValueError(
            f"Pixel ({u}, {v}) outside image bounds "
            f"[{intrinsics.width} x {intrinsics.height}]"
        )
    z = float(depth_m)
    if not np.isfinite(z) or z <= 0.0:
        raise ValueError(f"Invalid metric depth {depth_m!r}; must be finite and > 0")

    x = (float(u) - intrinsics.cx) * z / intrinsics.fx
    y = (float(v) - intrinsics.cy) * z / intrinsics.fy
    return np.array([x, y, z], dtype=float)


def backproject_pixels(
    uv: Sequence[Sequence[float]] | np.ndarray,
    depths_m: Sequence[float] | np.ndarray,
    intrinsics: CameraIntrinsics,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project a batch of ``(u, v)`` pixels and depths into camera XYZ (m).

    Returns ``(points_cam, valid_mask)`` where ``points_cam`` has shape ``(M, 3)``
    containing only in-bounds pixels with finite ``depth > 0``, and
    ``valid_mask`` is a boolean array of length ``N`` matching the input batch.
    """
    uv_arr = np.asarray(uv, dtype=float)
    z_arr = np.asarray(depths_m, dtype=float)
    if uv_arr.ndim != 2 or uv_arr.shape[1] != 2:
        raise ValueError(f"Expected uv shape (N, 2), got {uv_arr.shape}")
    if z_arr.shape != (uv_arr.shape[0],):
        raise ValueError(
            f"Expected depths shape ({uv_arr.shape[0]},), got {z_arr.shape}"
        )

    u_col = uv_arr[:, 0]
    v_col = uv_arr[:, 1]
    valid = (
        np.isfinite(u_col)
        & np.isfinite(v_col)
        & np.isfinite(z_arr)
        & (u_col >= 0.0)
        & (u_col < float(intrinsics.width))
        & (v_col >= 0.0)
        & (v_col < float(intrinsics.height))
        & (z_arr > 0.0)
    )

    if not np.any(valid):
        return np.zeros((0, 3), dtype=float), valid

    u_v = u_col[valid]
    v_v = v_col[valid]
    z_v = z_arr[valid]
    x_v = (u_v - intrinsics.cx) * z_v / intrinsics.fx
    y_v = (v_v - intrinsics.cy) * z_v / intrinsics.fy
    return np.column_stack((x_v, y_v, z_v)), valid


def backproject_to_world(
    uv: Sequence[Sequence[float]] | np.ndarray,
    depths_m: Sequence[float] | np.ndarray,
    intrinsics: CameraIntrinsics,
    extrinsics: CameraExtrinsics,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project pixels into camera frame and transform valid points to world XYZ (m)."""
    pts_cam, valid = backproject_pixels(uv, depths_m, intrinsics)
    if pts_cam.shape[0] == 0:
        return pts_cam, valid
    return extrinsics.camera_to_world(pts_cam), valid
