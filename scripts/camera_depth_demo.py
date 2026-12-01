"""Milestone 6 demo: capture metric depth and save both raw .npy and colormap PNG."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

import cv2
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
    RGBDCamera,
    depth_to_colormap,
    load_perception_config,
)

logger = logging.getLogger(__name__)


def capture_and_save_depth(
    depth_npy_path: Path,
    colormap_png_path: Path,
    show: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Render metric depth, store exact float32 metres, and export a TURBO visualization."""
    sim_cfg = load_simulation_config()
    perc_cfg = load_perception_config()
    model, data = load_model(sim_cfg.model.path)

    fk = ForwardKinematics(model, sim_cfg.model.end_effector_site, sim_cfg.model.joints)
    arm = RobotController(model, data, fk, sim_cfg.model.actuators, sim_cfg.controller)
    gripper = GripperController(model, data, sim_cfg.gripper)

    arm.set_configuration_deg(perc_cfg.observe_arm_angles_deg)
    gripper.set_configuration_width_m(sim_cfg.gripper.open_width_m)
    mujoco.mj_forward(model, data)

    with RGBDCamera(model, perc_cfg) as camera:
        depth_m, valid_mask = camera.capture_depth(data)

    depth_npy_path.parent.mkdir(parents=True, exist_ok=True)
    colormap_png_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(depth_npy_path, depth_m)

    colormap_rgb = depth_to_colormap(
        depth_m,
        min_depth_m=0.80,
        max_depth_m=1.60,
    )
    colormap_bgr = cv2.cvtColor(colormap_rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(colormap_png_path), colormap_bgr):
        raise OSError(f"Failed to write depth colormap to {colormap_png_path}")

    valid_depths = depth_m[valid_mask]
    center_depth = float(depth_m[perc_cfg.height // 2, perc_cfg.width // 2])
    logger.info(
        "Captured metric depth: shape=%s valid=%.1f%% min=%.4fm median=%.4fm max=%.4fm center=%.4fm",
        depth_m.shape,
        100.0 * float(valid_mask.mean()),
        float(valid_depths.min()) if valid_depths.size else float("nan"),
        float(np.median(valid_depths)) if valid_depths.size else float("nan"),
        float(valid_depths.max()) if valid_depths.size else float("nan"),
        center_depth,
    )
    logger.info("Saved raw metric depth to %s", depth_npy_path)
    logger.info("Saved normalised depth colormap to %s", colormap_png_path)

    if show:
        cv2.imshow("Overhead Metric Depth (TURBO)", colormap_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return depth_m, valid_mask


def main() -> None:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    parser = argparse.ArgumentParser(
        description="Render metric depth from MuJoCo and export .npy + colormap PNG."
    )
    parser.add_argument(
        "--depth-npy",
        type=Path,
        default=_ROOT_DIR / "benchmarks" / "overhead_depth_m.npy",
        help="Destination path for raw metric depth (.npy, float32 metres).",
    )
    parser.add_argument(
        "--colormap-png",
        type=Path,
        default=_ROOT_DIR / "benchmarks" / "overhead_depth_colormap.png",
        help="Destination path for normalised depth colormap PNG.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the depth colormap in an OpenCV window.",
    )
    args = parser.parse_args()
    capture_and_save_depth(args.depth_npy, args.colormap_png, show=args.show)


if __name__ == "__main__":
    main()
