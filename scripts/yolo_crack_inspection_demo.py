
"""YOLO + CNN visual crack inspection demo."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import mujoco
import numpy as np
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from manipulation import (
    ForwardKinematics,
    RobotController,
    load_model,
    load_simulation_config,
)
from perception import RGBDCamera, load_perception_config
from perception.crack_inspector import CrackInspector


YOLO_WEIGHTS = (
    ROOT_DIR
    / "runs/segment/runs/segment/inspection_v1/weights/best.pt"
)


def extract_component_crop(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    padding_scale: float = 1.5,
) -> np.ndarray:
    """Extract a padded square crop without removing scratch pixels."""

    mask = np.asarray(mask) > 0.5

    if mask.shape != image_rgb.shape[:2]:
        mask = cv2.resize(
            mask.astype(np.uint8),
            (image_rgb.shape[1], image_rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

    ys, xs = np.where(mask)

    if len(xs) < 25:
        raise ValueError("YOLO mask is empty or too small")

    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    width = x_max - x_min + 1
    height = y_max - y_min + 1

    side = int(max(width, height) * padding_scale)
    center_x = (x_min + x_max) // 2
    center_y = (y_min + y_max) // 2

    half = side // 2

    x1 = max(0, center_x - half)
    y1 = max(0, center_y - half)
    x2 = min(image_rgb.shape[1], center_x + half)
    y2 = min(image_rgb.shape[0], center_y + half)

    crop = image_rgb[y1:y2, x1:x2]

    if crop.size == 0:
        raise ValueError("Extracted component crop is empty")

    return crop



def capture_scene():
    """Move to observation pose, settle the scene, and capture RGB-D."""

    sim_cfg = load_simulation_config()
    perc_cfg = load_perception_config()

    model, data = load_model(sim_cfg.model.path)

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

    # Set the observation pose.
    arm.set_configuration_deg(perc_cfg.observe_arm_angles_deg)
    mujoco.mj_forward(model, data)

    # Allow the simulation to settle.
    for _ in range(200):
        mujoco.mj_step(model, data)

    # Capture only after settling.
    with RGBDCamera(model, perc_cfg) as camera:
        frame = camera.capture_rgbd(
            data,
            include_segmentation=False,
        )

    return frame.rgb



def run_inspection(target_class: str = "block", show: bool = False):
    if not YOLO_WEIGHTS.is_file():
        raise FileNotFoundError(
            f"YOLO weights not found: {YOLO_WEIGHTS}"
        )

    print("Loading YOLO segmentation model...")
    yolo = YOLO(str(YOLO_WEIGHTS))

    print("Loading CNN crack inspector...")
    inspector = CrackInspector()

    print("Capturing camera image...")
    image_rgb = capture_scene()

    # Ultralytics expects an OpenCV-style BGR numpy image.
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    print("Running YOLO segmentation...")
    predictions = yolo.predict(
        source=image_bgr,
        conf=0.25,
        device="mps",
        retina_masks=True,
        verbose=False,
    )

    prediction = predictions[0]

    if prediction.boxes is None or prediction.masks is None:
        raise RuntimeError("YOLO did not return instance masks")

    class_ids = prediction.boxes.cls.cpu().numpy().astype(int)
    confidences = prediction.boxes.conf.cpu().numpy()
    masks = prediction.masks.data.cpu().numpy()

    class_names = prediction.names

    target_index = None

    for index, class_id in enumerate(class_ids):
        class_name = class_names[class_id]

        if class_name == target_class:
            target_index = index
            break

    if target_index is None:
        raise RuntimeError(
            f"YOLO did not detect target class: {target_class}"
        )

    confidence = float(confidences[target_index])
    mask = masks[target_index]

    print(f"Detected component: {target_class}")
    print(f"YOLO confidence: {confidence:.4f}")

    # Extract the component crop from the original RGB image.
    crop_rgb = extract_component_crop(image_rgb, mask, padding_scale=1.5,)
    print(f"Camera resolution: {image_rgb.shape[1]}x{image_rgb.shape[0]}")
    print(f"Component crop resolution: {crop_rgb.shape[1]}x{crop_rgb.shape[0]}")

    cv2.imwrite(
        "runs/crack_inspection_crop.png",
        cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR),
    )

    if show:
        cv2.imshow(
            "Component crop",
            cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR),
        )
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # Run the trained CNN.
    result = inspector.inspect(crop_rgb)

    print("\n========== INSPECTION RESULT ==========")
    print(f"Component:          {target_class}")
    print(f"YOLO confidence:    {confidence:.4f}")
    print(f"Normal probability: {result.normal_probability:.4f}")
    print(f"Crack probability:  {result.crack_probability:.4f}")
    print(f"Decision:           {result.decision}")
    print("=======================================")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="YOLO + CNN robotic visual inspection"
    )

    parser.add_argument(
        "--object",
        default="block",
        choices=["block", "cylinder", "small_block"],
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the extracted component crop",
    )

    args = parser.parse_args()

    run_inspection(
        target_class=args.object,
        show=args.show,
    )


if __name__ == "__main__":
    main()
