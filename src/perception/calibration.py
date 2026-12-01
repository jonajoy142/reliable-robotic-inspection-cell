"""Pinhole camera intrinsic calibration derived from MuJoCo camera parameters."""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics for a perspective RGB-D sensor.

    Follows the standard OpenCV pixel convention: ``u`` increases rightward
    across ``[0, width)``, ``v`` increases downward across ``[0, height)``,
    and principal point ``(cx, cy)`` sits at the image centre
    ``((width - 1) / 2, (height - 1) / 2)``.
    """

    width: int
    height: int
    fovy_deg: float
    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def matrix(self) -> np.ndarray:
        """Return the ``3 x 3`` pinhole intrinsic matrix ``K``."""
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

    @property
    def fovx_deg(self) -> float:
        """Horizontal field of view in degrees implied by ``width`` and ``fx``."""
        return math.degrees(2.0 * math.atan(self.width / (2.0 * self.fx)))

    @classmethod
    def from_fovy(
        cls,
        width: int,
        height: int,
        fovy_deg: float,
    ) -> CameraIntrinsics:
        """Compute square-pixel pinhole intrinsics from image size and vertical FOV.

        Relation: ``fy = (height / 2) / tan(fovy / 2)`` and ``fx = fy``.
        """
        if width <= 0 or height <= 0:
            raise ValueError(f"Resolution must be positive, got {width}x{height}")
        if not (0.0 < fovy_deg < 180.0):
            raise ValueError(f"fovy_deg must be in (0, 180), got {fovy_deg}")

        fy = (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
        fx = fy
        cx = (width - 1) / 2.0
        cy = (height - 1) / 2.0
        return cls(
            width=int(width),
            height=int(height),
            fovy_deg=float(fovy_deg),
            fx=float(fx),
            fy=float(fy),
            cx=float(cx),
            cy=float(cy),
        )

    @classmethod
    def from_mujoco(
        cls,
        model: mujoco.MjModel,
        camera_name: str,
        width: int,
        height: int,
    ) -> CameraIntrinsics:
        """Extract vertical FOV from ``model.cam_fovy`` and construct intrinsics."""
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id == -1:
            raise ValueError(f"Camera '{camera_name}' not found in MuJoCo model")
        if int(model.cam_projection[cam_id]) == int(
            mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC
        ):
            raise ValueError(f"Camera '{camera_name}' is orthographic; pinhole required")
        fovy_deg = float(model.cam_fovy[cam_id])
        return cls.from_fovy(width=width, height=height, fovy_deg=fovy_deg)
