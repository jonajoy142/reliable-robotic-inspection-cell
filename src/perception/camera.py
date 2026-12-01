"""Reusable MuJoCo RGB-D + segmentation camera acquisition module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from perception.calibration import CameraIntrinsics
from perception.camera_config import CameraConfig
from perception.depth import sanitize_metric_depth
from perception.transforms import CameraExtrinsics


@dataclass(frozen=True)
class RGBDFrame:
    """Single synchronised RGB-D observation with calibration and valid-depth mask."""

    rgb: np.ndarray
    depth_m: np.ndarray
    valid_mask: np.ndarray
    segmentation: np.ndarray | None
    intrinsics: CameraIntrinsics
    extrinsics: CameraExtrinsics


class RGBDCamera:
    """Manages a persistent ``mujoco.Renderer`` to acquire RGB, depth, and segmentation."""

    def __init__(
        self,
        model: mujoco.MjModel,
        config: CameraConfig,
    ) -> None:
        self.model = model
        self.config = config
        self.camera_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, config.camera_name
        )
        if self.camera_id == -1:
            raise ValueError(
                f"Camera '{config.camera_name}' not found in MuJoCo model"
            )

        self.intrinsics = CameraIntrinsics.from_mujoco(
            model=model,
            camera_name=config.camera_name,
            width=config.width,
            height=config.height,
        )
        self._renderer: mujoco.Renderer | None = None

    def _ensure_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model,
                height=self.config.height,
                width=self.config.width,
            )
        return self._renderer

    def get_extrinsics(self, data: mujoco.MjData) -> CameraExtrinsics:
        """Compute live ``T_world_camera`` and ``T_camera_world`` for ``data``."""
        return CameraExtrinsics.from_mujoco(
            self.model, data, self.config.camera_name
        )

    def capture_rgb(self, data: mujoco.MjData) -> np.ndarray:
        """Render an ``(H, W, 3)`` ``uint8`` RGB image from the configured camera."""
        renderer = self._ensure_renderer()
        renderer.disable_depth_rendering()
        renderer.disable_segmentation_rendering()
        renderer.update_scene(data, camera=self.config.camera_name)
        rgb = renderer.render()
        return np.asarray(rgb, dtype=np.uint8).copy()

    def capture_depth(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """Render metric depth ``(H, W)`` in metres and boolean ``valid_mask``."""
        renderer = self._ensure_renderer()
        renderer.enable_depth_rendering()
        try:
            renderer.update_scene(data, camera=self.config.camera_name)
            raw_metric = renderer.render()
        finally:
            renderer.disable_depth_rendering()

        return sanitize_metric_depth(
            raw_metric,
            min_depth_m=self.config.depth_min_m,
            max_depth_m=self.config.depth_max_m,
        )

    def capture_segmentation(self, data: mujoco.MjData) -> np.ndarray:
        """Render MuJoCo per-pixel ``(objid, objtype)`` segmentation ``(H, W, 2)``."""
        renderer = self._ensure_renderer()
        renderer.enable_segmentation_rendering()
        try:
            renderer.update_scene(data, camera=self.config.camera_name)
            seg = renderer.render()
        finally:
            renderer.disable_segmentation_rendering()
        return np.asarray(seg, dtype=np.int32).copy()

    def capture_rgbd(
        self,
        data: mujoco.MjData,
        include_segmentation: bool = False,
    ) -> RGBDFrame:
        """Capture synchronised RGB, metric depth, calibration, and optional segmentation."""
        rgb = self.capture_rgb(data)
        depth_m, valid_mask = self.capture_depth(data)
        seg = self.capture_segmentation(data) if include_segmentation else None
        extrinsics = self.get_extrinsics(data)
        return RGBDFrame(
            rgb=rgb,
            depth_m=depth_m,
            valid_mask=valid_mask,
            segmentation=seg,
            intrinsics=self.intrinsics,
            extrinsics=extrinsics,
        )

    def close(self) -> None:
        """Release underlying MuJoCo OpenGL renderer resources."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __enter__(self) -> RGBDCamera:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
