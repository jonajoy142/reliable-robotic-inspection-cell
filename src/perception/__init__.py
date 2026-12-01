"""RGB-D camera sensing, calibration, 3D back-projection, and geometric localisation."""

from perception.back_projection import (
    backproject_pixel,
    backproject_pixels,
    backproject_to_world,
)
from perception.calibration import CameraIntrinsics
from perception.camera import RGBDCamera, RGBDFrame
from perception.camera_config import CameraConfig, load_perception_config
from perception.depth import (
    depth_to_colormap,
    get_clip_planes_m,
    ndc_to_metric_depth,
    sanitize_metric_depth,
)
from perception.localisation import (
    GeometricLocaliser,
    LocalisationResult,
    LocalisationStatus,
)
from perception.point_cloud import PointCloud, generate_point_cloud, plot_point_cloud
from perception.transforms import CameraExtrinsics

__all__ = [
    "CameraConfig",
    "CameraExtrinsics",
    "CameraIntrinsics",
    "GeometricLocaliser",
    "LocalisationResult",
    "LocalisationStatus",
    "PointCloud",
    "RGBDCamera",
    "RGBDFrame",
    "backproject_pixel",
    "backproject_pixels",
    "backproject_to_world",
    "depth_to_colormap",
    "generate_point_cloud",
    "get_clip_planes_m",
    "load_perception_config",
    "ndc_to_metric_depth",
    "plot_point_cloud",
    "sanitize_metric_depth",
]
