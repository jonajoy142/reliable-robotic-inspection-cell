"""Camera extrinsic poses and rigid-body transformations (Camera <-> World).

Frame Conventions
-----------------
- MuJoCo camera frame (OpenGL convention): ``+X`` right, ``+Y`` up,
  ``-Z`` along the viewing ray (optical axis points along ``-Z_mj``).
- Optical camera frame (OpenCV / pinhole convention): ``+X`` right (``+u``),
  ``+Y`` down (``+v``), ``+Z`` forward into the scene (metric depth ``Z > 0``).
- Conversion: ``p_mj = diag(1, -1, -1) @ p_optical``.
  Therefore ``R_world_optical = R_world_mj @ diag(1, -1, -1)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

_OPTICAL_TO_MUJOCO = np.diag([1.0, -1.0, -1.0])


@dataclass(frozen=True)
class CameraExtrinsics:
    """Rigid-body transforms between ``world`` and ``camera_optical_frame``."""

    camera_name: str
    position_world_m: np.ndarray
    rotation_world_mujoco: np.ndarray
    T_world_camera: np.ndarray
    T_camera_world: np.ndarray

    @classmethod
    def from_mujoco(
        cls,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        camera_name: str,
    ) -> CameraExtrinsics:
        """Read live camera pose from ``data.cam_xpos`` and ``data.cam_xmat``."""
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id == -1:
            raise ValueError(f"Camera '{camera_name}' not found in MuJoCo model")

        pos = np.asarray(data.cam_xpos[cam_id], dtype=float).copy()
        r_mj = np.asarray(data.cam_xmat[cam_id], dtype=float).reshape(3, 3).copy()
        r_world_opt = r_mj @ _OPTICAL_TO_MUJOCO

        t_world_cam = np.eye(4, dtype=float)
        t_world_cam[:3, :3] = r_world_opt
        t_world_cam[:3, 3] = pos

        # Orthogonal SE(3) inverse: R^T and -R^T p (never np.linalg.inv).
        r_cam_world = r_world_opt.T
        t_cam_world = np.eye(4, dtype=float)
        t_cam_world[:3, :3] = r_cam_world
        t_cam_world[:3, 3] = -r_cam_world @ pos

        return cls(
            camera_name=camera_name,
            position_world_m=pos,
            rotation_world_mujoco=r_mj,
            T_world_camera=t_world_cam,
            T_camera_world=t_cam_world,
        )

    def camera_to_world(self, points_cam: np.ndarray) -> np.ndarray:
        """Transform ``(3,)`` or ``(N, 3)`` points from optical camera frame to world."""
        return _apply_transform(self.T_world_camera, points_cam)

    def world_to_camera(self, points_world: np.ndarray) -> np.ndarray:
        """Transform ``(3,)`` or ``(N, 3)`` points from world frame to optical camera."""
        return _apply_transform(self.T_camera_world, points_world)


def _apply_transform(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a ``4 x 4`` SE(3) matrix to ``(3,)`` or ``(N, 3)`` coordinates."""
    pts = np.asarray(points, dtype=float)
    single = pts.ndim == 1
    if single:
        if pts.shape != (3,):
            raise ValueError(f"Expected 3D vector, got shape {pts.shape}")
        pts_2d = pts[np.newaxis, :]
    elif pts.ndim == 2 and pts.shape[1] == 3:
        pts_2d = pts
    else:
        raise ValueError(f"Expected shape (3,) or (N, 3), got {pts.shape}")

    rot = transform[:3, :3]
    trans = transform[:3, 3]
    out = pts_2d @ rot.T + trans
    return out[0] if single else out
