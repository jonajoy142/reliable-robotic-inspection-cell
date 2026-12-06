"""Explicit 5-frame SE(3) coordinate system for M13–M16 precision fixture positioning."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import mujoco
import numpy as np


FRAME_NAMES: tuple[str, ...] = (
    "robot_base",
    "camera",
    "fixture",
    "component",
    "reference_marker",
)


def yaw_to_rotation_matrix(yaw_rad: float) -> np.ndarray:
    """Return a planar Z-rotation matrix in SO(3)."""
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def rotation_matrix_to_yaw(rot: np.ndarray) -> float:
    """Extract yaw angle (rad, in ``[-pi, pi]``) of local ``+X`` projected onto world XY."""
    r = np.asarray(rot, dtype=float)
    return math.atan2(float(r[1, 0]), float(r[0, 0]))


@dataclass(frozen=True)
class TransformSE3:
    """Rigid-body transformation ``T_parent_child`` in SE(3)."""

    parent_frame: str
    child_frame: str
    matrix: np.ndarray

    def __post_init__(self) -> None:
        mat = np.asarray(self.matrix, dtype=float)
        if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
            raise ValueError("TransformSE3 matrix must be finite 4x4")
        object.__setattr__(self, "matrix", mat.copy())

    @classmethod
    def from_xyz_rot(
        cls,
        parent_frame: str,
        child_frame: str,
        xyz_m: Sequence[float] | np.ndarray,
        rot: np.ndarray,
    ) -> TransformSE3:
        mat = np.eye(4, dtype=float)
        mat[:3, :3] = np.asarray(rot, dtype=float)
        mat[:3, 3] = np.asarray(xyz_m, dtype=float)
        return cls(parent_frame=parent_frame, child_frame=child_frame, matrix=mat)

    @classmethod
    def from_xyz_yaw(
        cls,
        parent_frame: str,
        child_frame: str,
        xyz_m: Sequence[float] | np.ndarray,
        yaw_rad: float,
    ) -> TransformSE3:
        return cls.from_xyz_rot(
            parent_frame=parent_frame,
            child_frame=child_frame,
            xyz_m=xyz_m,
            rot=yaw_to_rotation_matrix(yaw_rad),
        )

    @property
    def translation_m(self) -> np.ndarray:
        return self.matrix[:3, 3].copy()

    @property
    def rotation(self) -> np.ndarray:
        return self.matrix[:3, :3].copy()

    @property
    def yaw_rad(self) -> float:
        return rotation_matrix_to_yaw(self.rotation)

    def inverse(self) -> TransformSE3:
        inv = np.eye(4, dtype=float)
        rt = self.matrix[:3, :3].T
        inv[:3, :3] = rt
        inv[:3, 3] = -rt @ self.matrix[:3, 3]
        return TransformSE3(
            parent_frame=self.child_frame,
            child_frame=self.parent_frame,
            matrix=inv,
        )

    def compose(self, other: TransformSE3) -> TransformSE3:
        """Compose ``self (A->B) @ other (B->C) -> (A->C)`` with frame-name check."""
        if self.child_frame != other.parent_frame:
            raise ValueError(
                f"Cannot compose ({self.parent_frame}->{self.child_frame}) with "
                f"({other.parent_frame}->{other.child_frame})"
            )
        return TransformSE3(
            parent_frame=self.parent_frame,
            child_frame=other.child_frame,
            matrix=self.matrix @ other.matrix,
        )

    def __matmul__(self, other: TransformSE3) -> TransformSE3:
        return self.compose(other)

    def transform_point(self, point_m: Sequence[float] | np.ndarray) -> np.ndarray:
        pt = np.asarray(point_m, dtype=float)
        if pt.shape != (3,):
            raise ValueError(f"Expected 3D point, got shape {pt.shape}")
        return (self.matrix[:3, :3] @ pt + self.matrix[:3, 3]).copy()


def pose_error_between(
    actual: TransformSE3,
    target: TransformSE3,
) -> tuple[float, float, float]:
    """Return ``(translation_error_m, total_rotation_error_deg, signed_yaw_error_deg)``."""
    trans_err = float(np.linalg.norm(actual.translation_m - target.translation_m))
    r_err = actual.rotation @ target.rotation.T
    quat = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(quat, r_err.reshape(9))
    if quat[0] < 0.0:
        quat = -quat
    sin_half = float(np.linalg.norm(quat[1:4]))
    cos_half = float(np.clip(quat[0], -1.0, 1.0))
    angle_deg = 0.0 if sin_half < 1e-12 else math.degrees(2.0 * math.atan2(sin_half, cos_half))
    dyaw = (actual.yaw_rad - target.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
    return trans_err, angle_deg, math.degrees(dyaw)


@dataclass(frozen=True)
class InspectionFrameTree:
    """Complete 5-frame coordinate tree rooted at ``robot_base`` (plus world relation)."""

    T_world_base: TransformSE3
    T_base_camera: TransformSE3
    T_base_fixture: TransformSE3
    T_fixture_marker: TransformSE3
    T_fixture_component: TransformSE3 | None = None

    @property
    def T_base_marker(self) -> TransformSE3:
        return self.T_base_fixture @ self.T_fixture_marker

    @property
    def T_world_fixture(self) -> TransformSE3:
        return self.T_world_base @ self.T_base_fixture

    @property
    def T_world_component(self) -> TransformSE3 | None:
        if self.T_fixture_component is None:
            return None
        return self.T_world_fixture @ self.T_fixture_component

    def fixture_from_camera_marker(self, T_camera_marker: TransformSE3) -> TransformSE3:
        """Resolve ``T_base_fixture`` through camera -> reference_marker -> fixture chain."""
        T_base_marker_obs = self.T_base_camera @ T_camera_marker
        return T_base_marker_obs @ self.T_fixture_marker.inverse()

    def world_point_to_base(self, world_xyz_m: Sequence[float] | np.ndarray) -> np.ndarray:
        return self.T_world_base.inverse().transform_point(world_xyz_m)

    def base_point_to_world(self, base_xyz_m: Sequence[float] | np.ndarray) -> np.ndarray:
        return self.T_world_base.transform_point(base_xyz_m)

    def world_pose_to_fixture(
        self, world_xyz_m: Sequence[float] | np.ndarray, world_rot: np.ndarray
    ) -> TransformSE3:
        T_world_comp = TransformSE3.from_xyz_rot("world", "component", world_xyz_m, world_rot)
        return self.T_world_fixture.inverse() @ T_world_comp

    @classmethod
    def from_mujoco(
        cls,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        base_body: str = "robot_base",
        camera_name: str = "overhead_rgbd_camera",
        fixture_body: str = "assembly_fixture",
        marker_body: str = "reference_marker",
        component_body: str | None = "machined_bracket",
    ) -> InspectionFrameTree:
        """Construct the 5-frame tree from current MuJoCo model/data transforms."""
        mujoco.mj_forward(model, data)

        def body_tf(parent: str, body_name: str) -> TransformSE3:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if bid == -1:
                raise ValueError(f"Body '{body_name}' not found in model")
            return TransformSE3.from_xyz_rot(
                parent,
                body_name,
                data.xpos[bid],
                np.asarray(data.xmat[bid], dtype=float).reshape(3, 3),
            )

        T_world_base = TransformSE3.from_xyz_rot(
            "world", "robot_base", body_tf("world", base_body).translation_m, body_tf("world", base_body).rotation
        )
        T_base_world = T_world_base.inverse()

        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cid == -1:
            raise ValueError(f"Camera '{camera_name}' not found in model")
        r_mj = np.asarray(data.cam_xmat[cid], dtype=float).reshape(3, 3)
        r_opt = r_mj @ np.diag([1.0, -1.0, -1.0])
        T_world_camera = TransformSE3.from_xyz_rot("world", "camera", data.cam_xpos[cid], r_opt)
        T_base_camera = T_base_world @ T_world_camera

        T_world_fix_raw = body_tf("world", fixture_body)
        T_world_fixture = TransformSE3.from_xyz_rot(
            "world", "fixture", T_world_fix_raw.translation_m, T_world_fix_raw.rotation
        )
        T_base_fixture = T_base_world @ T_world_fixture

        T_world_mkr_raw = body_tf("world", marker_body)
        T_world_marker = TransformSE3.from_xyz_rot(
            "world", "reference_marker", T_world_mkr_raw.translation_m, T_world_mkr_raw.rotation
        )
        T_fixture_marker = T_world_fixture.inverse() @ T_world_marker

        T_fixture_component = None
        if component_body is not None:
            T_world_comp_raw = body_tf("world", component_body)
            T_world_comp = TransformSE3.from_xyz_rot(
                "world", "component", T_world_comp_raw.translation_m, T_world_comp_raw.rotation
            )
            T_fixture_component = T_world_fixture.inverse() @ T_world_comp

        return cls(
            T_world_base=T_world_base,
            T_base_camera=T_base_camera,
            T_base_fixture=T_base_fixture,
            T_fixture_marker=T_fixture_marker,
            T_fixture_component=T_fixture_component,
        )
