"""RGB-D camera sensing, calibration, 3D back-projection, and geometric localisation."""

from perception.back_projection import (
    backproject_pixel,
    backproject_pixels,
    backproject_to_world,
)
from perception.bracket_localisation import (
    BracketLocaliser,
    BracketPoseEstimate,
    MarkerPoseEstimate,
)
from perception.calibration import CameraIntrinsics
from perception.camera import RGBDCamera, RGBDFrame
from perception.camera_config import CameraConfig, load_perception_config
from perception.defect_randomiser import (
    ALL_WORLD_DEFECT_SPECS,
    COMPONENT_DEFECT_SPECS,
    DEFECT_SHAPES,
    ComponentDefectSpec,
    apply_random_defect,
    free_joint_addresses,
    set_body_free_pose,
)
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
from perception.frames import (
    FRAME_NAMES,
    InspectionFrameTree,
    TransformSE3,
    pose_error_between,
    rotation_matrix_to_yaw,
    yaw_to_rotation_matrix,
)
from perception.point_cloud import PointCloud, generate_point_cloud, plot_point_cloud
from perception.transforms import CameraExtrinsics

__all__ = [
    "ALL_WORLD_DEFECT_SPECS",
    "BracketLocaliser",
    "BracketPoseEstimate",
    "COMPONENT_DEFECT_SPECS",
    "CameraConfig",
    "MarkerPoseEstimate",
    "CameraExtrinsics",
    "CameraIntrinsics",
    "ComponentDefectSpec",
    "DEFECT_SHAPES",
    "GeometricLocaliser",
    "LocalisationResult",
    "LocalisationStatus",
    "PointCloud",
    "RGBDCamera",
    "RGBDFrame",
    "apply_random_defect",
    "backproject_pixel",
    "backproject_pixels",
    "backproject_to_world",
    "depth_to_colormap",
    "free_joint_addresses",
    "generate_point_cloud",
    "get_clip_planes_m",
    "load_perception_config",
    "ndc_to_metric_depth",
    "plot_point_cloud",
    "FRAME_NAMES",
    "InspectionFrameTree",
    "TransformSE3",
    "pose_error_between",
    "rotation_matrix_to_yaw",
    "sanitize_metric_depth",
    "set_body_free_pose",
    "yaw_to_rotation_matrix",
]
