
from pathlib import Path
import sys

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from manipulation import (
    ForwardKinematics,
    GripperController,
    RobotController,
    load_model,
    load_simulation_config,
)
from perception import RGBDCamera, load_perception_config


# MuJoCo geometry ID -> (class name, YOLO class ID)
CLASSES = {
    16: ("block", 0),
    17: ("cylinder", 1),
    18: ("small_block", 2),
}


def mask_to_yolo_polygon(mask, class_id, width, height):
    """Convert a binary instance mask into a YOLO segmentation polygon."""

    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        return None

    # Use the largest contour for this object.
    contour = max(contours, key=cv2.contourArea)

    # Simplify polygon while preserving its shape.
    contour = cv2.approxPolyDP(contour, 1.0, True)

    points = contour.reshape(-1, 2)

    if len(points) < 3:
        return None

    normalised = []

    for x, y in points:
        normalised.extend([
            x / width,
            y / height,
        ])

    return (
        str(class_id)
        + " "
        + " ".join(f"{value:.6f}" for value in normalised)
    )


def main():
    # Load simulation configuration and model.
    sim_cfg = load_simulation_config()
    perc_cfg = load_perception_config()

    model, data = load_model(sim_cfg.model.path)

    # Initialise robot and gripper.
    fk = ForwardKinematics(
        model,
        sim_cfg.model.end_effector_site,
        sim_cfg.model.joints,
    )

    arm = RobotController(
        model,
        data,
        fk,
        sim_cfg.model.actuators,
        sim_cfg.controller,
    )

    gripper = GripperController(
        model,
        data,
        sim_cfg.gripper,
    )

    # Move robot to observation pose.
    arm.set_configuration_deg(
        perc_cfg.observe_arm_angles_deg
    )

    gripper.set_configuration_width_m(
        sim_cfg.gripper.open_width_m
    )

    mujoco.mj_forward(model, data)

    # Capture RGB and segmentation.
    with RGBDCamera(model, perc_cfg) as camera:
        rgb = camera.capture_rgb(data)
        segmentation = camera.capture_segmentation(data)

    # Prepare output directory.
    output = (
        ROOT
        / "datasets"
        / "yolo"
        / "inspection_v1"
        / "debug"
    )

    output.mkdir(parents=True, exist_ok=True)

    height, width = segmentation.shape[:2]

    # Save original RGB image.
    cv2.imwrite(
        str(output / "sample_rgb.png"),
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
    )

    overlay = rgb.copy()
    label_lines = []

    # Process each object.
    for geom_id, (class_name, class_id) in CLASSES.items():

        # Extract pixels belonging to this geometry.
        mask = segmentation[:, :, 0] == geom_id
        pixel_count = int(mask.sum())

        print(
            f"Class {class_id}: {class_name} | "
            f"Geometry ID: {geom_id} | "
            f"Pixels: {pixel_count}"
        )

        # Save individual binary mask.
        cv2.imwrite(
            str(output / f"{class_name}_mask.png"),
            mask.astype(np.uint8) * 255,
        )

        # Convert mask into YOLO polygon.
        if pixel_count == 0:
            print(f"WARNING: {class_name} not visible")
            continue

        label = mask_to_yolo_polygon(
            mask,
            class_id,
            width,
            height,
        )

        if label is None:
            print(f"WARNING: Could not create polygon for {class_name}")
            continue

        label_lines.append(label)

        # Visualise mask on RGB image.
        overlay[mask] = (
            0.5 * overlay[mask]
            + 0.5 * np.array([0, 255, 0])
        ).astype(np.uint8)

    # Save YOLO segmentation labels.
    label_path = output / "sample_rgb.txt"

    label_path.write_text(
        "\n".join(label_lines) + "\n"
    )

    # Save visual overlay.
    cv2.imwrite(
        str(output / "sample_overlay.png"),
        cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
    )

    print(f"\nYOLO labels saved: {label_path}")
    print(f"Debug images saved: {output}")
    print(f"Objects labelled: {len(label_lines)}")


if __name__ == "__main__":
    main()
