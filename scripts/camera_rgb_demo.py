
"""Capture overhead RGB images with configurable visual defect conditions."""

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
    condition: str = "defective",
    show: bool = False,
) -> tuple[np.ndarray, Path]:

    sim_cfg = load_simulation_config()
    perc_cfg = load_perception_config()
    model, data = load_model(sim_cfg.model.path)

    # Toggle the visual-only scratch.
    scratch_id = model.geom("part_block_scratch").id
    model.geom_rgba[scratch_id, 3] = (
        0.0 if condition == "normal" else 1.0
    )

    fk = ForwardKinematics(
        model,
        sim_cfg.model.end_effector_site,
        sim_cfg.model.joints,
    )

    arm = RobotController(
        model, data, fk,
        sim_cfg.model.actuators,
        sim_cfg.controller,
    )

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
        "Condition=%s | Image=%s | Shape=%s",
        condition,
        output_path,
        rgb.shape,
    )

    if show:
        cv2.imshow(f"Inspection: {condition}", bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return rgb, output_path


def main() -> None:

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Capture normal or defective inspection images."
    )

    parser.add_argument(
        "--condition",
        choices=["normal", "defective"],
        default="defective",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--show",
        action="store_true",
    )

    args = parser.parse_args()

    output_path = args.output or (
        _ROOT_DIR / "benchmarks" / f"inspection_{args.condition}.png"
    )

    capture_and_save_rgb(
        output_path,
        condition=args.condition,
        show=args.show,
    )


if __name__ == "__main__":
    main()
