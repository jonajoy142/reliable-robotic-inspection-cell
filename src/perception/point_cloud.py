"""RGB-D point-cloud reconstruction, downsampling, and optional 3D plotting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from perception.back_projection import backproject_pixels
from perception.calibration import CameraIntrinsics
from perception.transforms import CameraExtrinsics


@dataclass(frozen=True)
class PointCloud:
    """Coloured 3D point cloud in metres with associated ``uint8`` RGB colours."""

    points_xyz: np.ndarray
    colors_rgb: np.ndarray
    frame_id: str

    @property
    def num_points(self) -> int:
        """Return the number of valid 3D points in the cloud."""
        return int(self.points_xyz.shape[0])


def generate_point_cloud(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    extrinsics: CameraExtrinsics | None = None,
    stride: int = 1,
    min_depth_m: float = 0.05,
    max_depth_m: float = 5.0,
) -> PointCloud:
    """Reconstruct an RGB-D point cloud from colour and metric depth images.

    Parameters
    ----------
    stride:
        Pixel subsampling stride (e.g. ``2`` samples every 2nd row and column)
        to bound memory and plotting overhead.
    extrinsics:
        When provided, points are transformed into ``world`` coordinates;
        otherwise points remain in ``camera_optical_frame``.
    """
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    if rgb.shape[:2] != (intrinsics.height, intrinsics.width):
        raise ValueError(
            f"RGB shape {rgb.shape[:2]} does not match intrinsics "
            f"({intrinsics.height}, {intrinsics.width})"
        )
    if depth_m.shape != (intrinsics.height, intrinsics.width):
        raise ValueError(
            f"Depth shape {depth_m.shape} does not match intrinsics "
            f"({intrinsics.height}, {intrinsics.width})"
        )

    v_coords = np.arange(0, intrinsics.height, stride, dtype=float)
    u_coords = np.arange(0, intrinsics.width, stride, dtype=float)
    uu, vv = np.meshgrid(u_coords, v_coords)

    depth_sub = depth_m[::stride, ::stride]
    rgb_sub = rgb[::stride, ::stride]

    finite_range = (
        np.isfinite(depth_sub)
        & (depth_sub >= float(min_depth_m))
        & (depth_sub <= float(max_depth_m))
    )
    if not np.any(finite_range):
        frame = "world" if extrinsics is not None else "camera_optical_frame"
        return PointCloud(
            points_xyz=np.zeros((0, 3), dtype=float),
            colors_rgb=np.zeros((0, 3), dtype=np.uint8),
            frame_id=frame,
        )

    uv_valid = np.column_stack((uu[finite_range], vv[finite_range]))
    z_valid = depth_sub[finite_range]
    colors_valid = np.asarray(rgb_sub[finite_range], dtype=np.uint8)

    pts_cam, mask = backproject_pixels(uv_valid, z_valid, intrinsics)
    colors_valid = colors_valid[mask]

    if extrinsics is not None and pts_cam.shape[0] > 0:
        pts_out = extrinsics.camera_to_world(pts_cam)
        frame = "world"
    else:
        pts_out = pts_cam
        frame = "camera_optical_frame"

    return PointCloud(
        points_xyz=pts_out,
        colors_rgb=colors_valid,
        frame_id=frame,
    )


def plot_point_cloud(
    cloud: PointCloud,
    output_path: Path | str | None = None,
    show: bool = False,
    max_display_points: int = 8000,
) -> Path | None:
    """Render a 3D Matplotlib scatter preview of ``cloud``."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = cloud.points_xyz
    cols = cloud.colors_rgb.astype(float) / 255.0
    if pts.shape[0] > max_display_points:
        step = max(1, pts.shape[0] // max_display_points)
        pts = pts[::step]
        cols = cols[::step]

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    if pts.shape[0] > 0:
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=cols, s=3, alpha=0.85)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(f"RGB-D Point Cloud ({cloud.frame_id}, {cloud.num_points} pts)")

    saved: Path | None = None
    if output_path is not None:
        saved = Path(output_path)
        saved.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saved, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return saved
