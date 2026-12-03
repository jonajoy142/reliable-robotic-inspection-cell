
"""Test YOLO-based 3D localisation using a MuJoCo RGB-D observation."""

from __future__ import annotations

from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from manipulation import (  # noqa: E402
    ForwardKinematics,
    GripperController,
    RobotController,
    load_model,
    load_simulation_config,
)

from perception import RGBDCamera, load_perception_config  # noqa: E402
from perception.yolo_localisation import YOLOLocaliser  # noqa: E402


WEIGHTS = (
    ROOT_DIR
    / "runs/segment/runs/segment/inspection_v1/weights/best.pt"
)

CLASS_TO_BODY = {
    "block": "part_block",
    "cylinder": "part_cylinder",
    "small_block": "part_small_block",
}


def main() -> None:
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

    gripper = GripperController(model, data, sim_cfg.gripper)

    # Move robot to the observation pose.
    arm.set_configuration_deg(perc_cfg.observe_arm_angles_deg)
    gripper.set_configuration_width_m(sim_cfg.gripper.open_width_m)
    mujoco.mj_forward(model, data)

    # Capture RGB and depth WITHOUT simulator segmentation.
    with RGBDCamera(model, perc_cfg) as camera:
        frame = camera.capture_rgbd(
            data,
            include_segmentation=False,
        )

    assert frame.segmentation is None, (
        "Unexpected simulator segmentation in AI observation"
    )

    # Load trained YOLO model.
    localiser = YOLOLocaliser(
        weights_path=WEIGHTS,
        confidence=0.25,
        device="mps",
        min_object_pixels=perc_cfg.min_object_pixels,
    )

    # Estimate 3D positions.
    results = localiser.localise(frame)

    print("\n========== YOLO 3D LOCALISATION ==========")
    print(f"RGB shape: {frame.rgb.shape}")
    print(f"Depth shape: {frame.depth_m.shape}")
    print(f"Valid depth pixels: {np.count_nonzero(frame.valid_mask)}")
    print(f"Simulator segmentation: {frame.segmentation}")

    print(f"\nDetected objects: {len(results)}")

    for result in results:
        print(f"\nObject: {result.class_name}")
        print(f"Confidence: {result.confidence:.3f}")
        print(f"Mask pixels: {result.pixel_count}")
        print(f"Valid depth pixels: {result.valid_depth_count}")
        print(f"Valid: {result.valid}")
        print(f"Reason: {result.reason}")

        if result.estimated_surface_world_m is not None:
            position = result.estimated_surface_world_m
            print(
                "Estimated surface position (world XYZ): "
                f"{position.round(4)} m"
            )

        # Ground truth is used only for evaluation, never by YOLO.
        body_name = CLASS_TO_BODY.get(result.class_name)

        if body_name is not None:
            body_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_BODY,
                body_name,
            )

            if body_id != -1:
                ground_truth = data.xpos[body_id].copy()
                print(
                    "Simulator ground-truth body centre: "
                    f"{ground_truth.round(4)} m"
                )


if __name__ == "__main__":
    main()
