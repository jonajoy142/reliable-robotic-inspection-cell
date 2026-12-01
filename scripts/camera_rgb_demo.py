"""Milestone 6 demo: capture and save an RGB image from the overhead MuJoCo camera."""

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
from perception import RGBDCamera, load_perception_config  # noqa: E402

logger = logging.getLogger(__name__)


def capture_and_save_rgb(
    output_path: Path,
    show: bool = False,
) -> tuple[np.ndarray, Path]:
    """Render an overhead RGB frame after moving the arm to the observation pose."""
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
        rgb = camera.capture_rgb(data)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(output_path), bgr):
        raise OSError(f"Failed to write RGB image to {output_path}")

    logger.info(
        "Captured RGB image: shape=%s dtype=%s range=[%d, %d] mean=%.2f saved=%s",
        rgb.shape,
        rgb.dtype,
        int(rgb.min()),
        int(rgb.max()),
        float(rgb.mean()),
        output_path,
    )

    if show:
        cv2.imshow("Overhead RGB Camera", bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return rgb, output_path


def main() -> None:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    parser = argparse.ArgumentParser(
        description="Render and save an overhead RGB frame from MuJoCo."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_ROOT_DIR / "benchmarks" / "overhead_rgb.png",
        help="Destination path for the rendered RGB PNG.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the captured RGB frame in an OpenCV window.",
    )
    args = parser.parse_args()
    capture_and_save_rgb(args.output, show=args.show)


if __name__ == "__main__":
    main()
