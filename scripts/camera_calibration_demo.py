"""Milestone 6 demo: inspect pinhole intrinsics, camera extrinsics, and depth geometry."""

from __future__ import annotations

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
    RGBDCamera,
    backproject_pixel,
    get_clip_planes_m,
    load_perception_config,
    ndc_to_metric_depth,
)

logger = logging.getLogger(__name__)


def run_calibration_inspection() -> None:
    """Print K, T_world_camera, T_camera_world, clip planes, and round-trip checks."""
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
    near_m, far_m = get_clip_planes_m(model)

    inv_err = float(
        np.max(np.abs(extrinsics.T_world_camera @ extrinsics.T_camera_world - np.eye(4)))
    )
    logger.info(
        "Camera '%s' (%dx%d): fovy=%.2f deg, fovx=%.2f deg, fx=%.3f, fy=%.3f, cx=%.2f, cy=%.2f",
        perc_cfg.camera_name,
        intrinsics.width,
        intrinsics.height,
        intrinsics.fovy_deg,
        intrinsics.fovx_deg,
        intrinsics.fx,
        intrinsics.fy,
        intrinsics.cx,
        intrinsics.cy,
    )
    logger.info("Intrinsics K:\n%s", np.round(intrinsics.matrix, 3))
    logger.info("T_world_camera (world <- OpenCV optical):\n%s", np.round(extrinsics.T_world_camera, 5))
    logger.info("T_camera_world (OpenCV optical <- world):\n%s", np.round(extrinsics.T_camera_world, 5))
    logger.info("Transform inverse max abs error: %.3e", inv_err)
    logger.info("MuJoCo clip planes: near=%.4f m, far=%.4f m", near_m, far_m)

    sample_ndc = 0.015
    logger.info(
        "NDC->metric check (ndc=%.4f, reversed_z=True): %.4f m",
        sample_ndc,
        ndc_to_metric_depth(sample_ndc, near_m, far_m, reversed_z=True),
    )

    with RGBDCamera(model, perc_cfg) as camera:
        depth_m, _ = camera.capture_depth(data)

    u_c = int(round(intrinsics.cx))
    v_c = int(round(intrinsics.cy))
    center_depth_m = float(depth_m[v_c, u_c])
    p_cam = backproject_pixel(u_c, v_c, center_depth_m, intrinsics)
    p_world = extrinsics.camera_to_world(p_cam)
    p_cam_roundtrip = extrinsics.world_to_camera(p_world)
    roundtrip_err = float(np.linalg.norm(p_cam_roundtrip - p_cam))

    logger.info(
        "Center pixel (%d, %d): depth=%.4f m -> P_cam=%s -> P_world=%s (roundtrip err=%.3e m)",
        u_c,
        v_c,
        center_depth_m,
        np.round(p_cam, 5).tolist(),
        np.round(p_world, 5).tolist(),
        roundtrip_err,
    )


def main() -> None:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    run_calibration_inspection()


if __name__ == "__main__":
    main()
