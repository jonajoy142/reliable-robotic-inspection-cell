"""Metric depth conversion, clipping validation, and depth-map visualisation."""

from __future__ import annotations

import cv2
import mujoco
import numpy as np


def get_clip_planes_m(model: mujoco.MjModel) -> tuple[float, float]:
    """Return MuJoCo's metric ``(znear_m, zfar_m)`` clipping planes."""
    extent = float(model.stat.extent)
    return float(model.vis.map.znear) * extent, float(model.vis.map.zfar) * extent


def ndc_to_metric_depth(
    ndc_depth: np.ndarray,
    near_m: float,
    far_m: float,
    reversed_z: bool = True,
) -> np.ndarray:
    """Convert raw OpenGL ``[0, 1]`` depth buffer values into metric depth (m).

    MuJoCo 4.0 ``Renderer.enable_depth_rendering()`` uses reversed-Z
    (``mjDEPTH_ZEROFAR``) internally and already returns metric metres.
    This utility handles raw OpenGL buffers directly for calibration and
    unit verification.
    """
    if near_m <= 0.0 or far_m <= near_m:
        raise ValueError(f"Invalid clip planes: near={near_m}, far={far_m}")

    z = np.asarray(ndc_depth, dtype=np.float64)
    if reversed_z:
        c_coef = 0.5 * (far_m + near_m) / (far_m - near_m) - 0.5
        d_coef = (far_m * near_m) / (far_m - near_m)
        denom = z + c_coef
        out = np.where(np.abs(denom) > 1e-12, d_coef / denom, far_m)
    else:
        ndc = 2.0 * z - 1.0
        denom = far_m + near_m - ndc * (far_m - near_m)
        out = np.where(np.abs(denom) > 1e-12, (2.0 * near_m * far_m) / denom, far_m)
    return out.astype(np.float32)


def sanitize_metric_depth(
    depth_m: np.ndarray,
    min_depth_m: float,
    max_depth_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter non-finite and out-of-range depth pixels, returning ``(clean, valid_mask)``."""
    arr = np.asarray(depth_m, dtype=np.float32)
    valid_mask = (
        np.isfinite(arr)
        & (arr >= float(min_depth_m))
        & (arr <= float(max_depth_m))
    )
    clean = np.where(valid_mask, arr, np.nan).astype(np.float32)
    return clean, valid_mask


def depth_to_colormap(
    depth_m: np.ndarray,
    min_depth_m: float,
    max_depth_m: float,
) -> np.ndarray:
    """Normalise metric depth to a 3-channel RGB visualisation (``uint8``).

    Keeps the original ``depth_m`` array untouched. Invalid/NaN pixels are
    rendered black ``(0, 0, 0)``.
    """
    arr = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(arr) & (arr >= min_depth_m) & (arr <= max_depth_m)
    span = max(float(max_depth_m - min_depth_m), 1e-6)

    norm = np.zeros(arr.shape, dtype=np.uint8)
    if np.any(valid):
        scaled = np.clip((arr[valid] - min_depth_m) / span, 0.0, 1.0)
        # Closer objects appear brighter/warmer (inverted distance).
        norm[valid] = np.round((1.0 - scaled) * 255.0).astype(np.uint8)

    bgr = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    bgr[~valid] = 0
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
