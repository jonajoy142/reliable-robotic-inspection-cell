"""Configuration dataclasses and loader for overhead RGB-D perception."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from manipulation.config import DEFAULT_CONFIG_PATH, load_yaml_mapping


@dataclass(frozen=True)
class CameraConfig:
    """Configuration for the simulated RGB-D camera and geometric localisation."""

    camera_name: str
    width: int
    height: int
    depth_min_m: float
    depth_max_m: float
    point_cloud_stride: int
    min_object_pixels: int
    max_localisation_error_m: float
    table_surface_z_m: float
    observe_arm_angles_deg: tuple[float, ...]


def load_perception_config(config_path: Path | str | None = None) -> CameraConfig:
    """Load and validate the ``perception`` section of ``simulation.yaml``."""
    resolved = (
        Path(config_path).resolve()
        if config_path is not None
        else DEFAULT_CONFIG_PATH
    )
    if not resolved.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")

    raw = load_yaml_mapping(resolved)
    p = raw["perception"]
    width = int(p["width"])
    height = int(p["height"])
    depth_min = float(p["depth_min_m"])
    depth_max = float(p["depth_max_m"])
    stride = int(p["point_cloud_stride"])
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid camera resolution: {width}x{height}")
    if depth_min <= 0.0 or depth_max <= depth_min:
        raise ValueError(
            f"Invalid depth bounds: [{depth_min}, {depth_max}] m"
        )
    if stride <= 0:
        raise ValueError(f"point_cloud_stride must be positive, got {stride}")

    return CameraConfig(
        camera_name=str(p["camera_name"]),
        width=width,
        height=height,
        depth_min_m=depth_min,
        depth_max_m=depth_max,
        point_cloud_stride=stride,
        min_object_pixels=int(p["min_object_pixels"]),
        max_localisation_error_m=float(p["max_localisation_error_m"]),
        table_surface_z_m=float(p["table_surface_z_m"]),
        observe_arm_angles_deg=tuple(
            float(a) for a in p["observe_arm_angles_deg"]
        ),
    )
