"""Milestone 6 demo: reconstruct and plot a world-frame RGB-D point cloud."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

import mujoco
import numpy as np

_ROOT_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _ROOT_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import (  # noqa: E402
    ForwardKinematics,
    GripperController,
    RobotController,
    load_model,
    load_simulation_config,
)
from perception import (  # noqa: E402
    CameraExtrinsics,
    CameraIntrinsics,
    PointCloud,
    RGBDCamera,
    generate_point_cloud,
    load_perception_config,
    plot_point_cloud,
)

logger = logging.getLogger(__name__)


def build_and_save_point_cloud(
    output_path: Path,
    stride: int | None = None,
    show: bool = False,
) -> PointCloud:
    """Capture overhead RGB-D, back-project to world 3D points, and save 3D plot."""
    sim_cfg = load_simulation_config()
    perc_cfg = load_perception_config()
    model, data = load_model(sim_cfg.model.path)

    fk = ForwardKinematics(model, sim_cfg.model.end_effector_site, sim_cfg.model.joints)
    arm = RobotController(model, data, fk, sim_cfg.model.actuators, sim_cfg.controller)
    gripper = GripperController(model, data, sim_cfg.gripper)
    arm.set_configuration_deg(perc_cfg.observe_arm_angles_deg)
    gripper.set_configuration_width_m(sim_cfg.gripper.open_width_m)
    mujoco.mj_forward(model, data)

    intrinsics = CameraIntrinsics.from_mujoco(
        model, perc_cfg.camera_name, perc_cfg.width, perc_cfg.height
    )
    extrinsics = CameraExtrinsics.from_mujoco(model, data, perc_cfg.camera_name)

    with RGBDCamera(model, perc_cfg) as camera:
        frame = camera.capture_rgbd(data, include_segmentation=False)

    cloud = generate_point_cloud(
        rgb=frame.rgb,
        depth_m=frame.depth_m,
        intrinsics=intrinsics,
        extrinsics=extrinsics,
        stride=perc_cfg.point_cloud_stride if stride is None else stride,
        min_depth_m=perc_cfg.depth_min_m,
        max_depth_m=perc_cfg.depth_max_m,
    )

    mins = cloud.points_xyz.min(axis=0)
    maxs = cloud.points_xyz.max(axis=0)
    logger.info(
        "Point cloud (%s): count=%d stride=%d bounds_min=%s bounds_max=%s median_z=%.4fm",
        cloud.frame_id,
        cloud.num_points,
        perc_cfg.point_cloud_stride if stride is None else stride,
        np.round(mins, 4).tolist(),
        np.round(maxs, 4).tolist(),
        float(np.median(cloud.points_xyz[:, 2])),
    )

    plot_point_cloud(
        cloud,
        output_path=output_path,
        show=show,
    )
    logger.info("Saved 3D point cloud plot to %s", output_path)
    return cloud


def main() -> None:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    parser = argparse.ArgumentParser(
        description="Reconstruct and plot a 3D world-frame RGB-D point cloud from MuJoCo."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_ROOT_DIR / "benchmarks" / "point_cloud_world.png",
        help="Destination PNG path for the 3D point cloud plot.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Pixel subsampling stride (defaults to perception.point_cloud_stride).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the interactive Matplotlib 3D point cloud window.",
    )
    args = parser.parse_args()
    build_and_save_point_cloud(args.output, stride=args.stride, show=args.show)


if __name__ == "__main__":
    main()
