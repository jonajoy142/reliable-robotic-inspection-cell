
from pathlib import Path
import argparse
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


# MuJoCo geometry IDs -> YOLO classes
CLASSES = {
    16: ("block", 0),
    17: ("cylinder", 1),
    18: ("small_block", 2),
}

# Free-joint names and object half-heights
OBJECTS = [
    ("part_block_joint", 0.025),
    ("part_cylinder_joint", 0.030),
    ("part_small_block_joint", 0.018),
]

TABLE_X = 0.55
TABLE_Y = 0.0
TABLE_Z_TOP = 0.35

# Conservative placement boundaries
X_RANGE = (0.21, 0.89)
Y_RANGE = (-0.39, 0.39)

# Minimum centre-to-centre distance
MIN_DISTANCE = 0.09


def randomise_objects(model, data, rng):
    """Place three objects at random, non-overlapping positions."""

    positions = []

    for joint_name, half_height in OBJECTS:
        joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            joint_name,
        )

        if joint_id == -1:
            raise ValueError(f"Joint not found: {joint_name}")

        qpos_address = model.jnt_qposadr[joint_id]

        # Try random positions until a non-overlapping position is found.
        for attempt in range(200):
            x = rng.uniform(*X_RANGE)
            y = rng.uniform(*Y_RANGE)

            valid = all(
                np.hypot(x - px, y - py) >= MIN_DISTANCE
                for px, py in positions
            )

            if valid:
                break
        else:
            raise RuntimeError(
                f"Could not place {joint_name} without overlap"
            )

        positions.append((x, y))

        yaw = rng.uniform(-np.pi, np.pi)

        # Free joint: x, y, z, qw, qx, qy, qz
        data.qpos[qpos_address:qpos_address + 7] = [
            x,
            y,
            TABLE_Z_TOP + half_height,
            np.cos(yaw / 2),
            0.0,
            0.0,
            np.sin(yaw / 2),
        ]

    mujoco.mj_forward(model, data)


def mask_to_yolo_polygon(mask, class_id):
    """Convert an instance mask into YOLO polygon format."""

    height, width = mask.shape

    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)

    contour = cv2.approxPolyDP(
        contour,
        1.0,
        True,
    )

    points = contour.reshape(-1, 2)

    if len(points) < 3:
        return None

    values = []

    for x, y in points:
        values.extend([
            x / width,
            y / height,
        ])

    return (
        str(class_id)
        + " "
        + " ".join(f"{value:.6f}" for value in values)
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.count <= 0 or args.start_index < 0:
        raise ValueError("Count must be positive and index non-negative")

    rng = np.random.default_rng(args.seed)

    dataset = ROOT / "datasets/yolo/inspection_v1"

    image_dir = dataset / "images" / args.split
    label_dir = dataset / "labels" / args.split

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    # Load simulation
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

    gripper = GripperController(
        model,
        data,
        sim_cfg.gripper,
    )

    # Keep robot in observation pose
    arm.set_configuration_deg(
        perc_cfg.observe_arm_angles_deg
    )

    gripper.set_configuration_width_m(
        sim_cfg.gripper.open_width_m
    )

    mujoco.mj_forward(model, data)

    # Capture samples
    with RGBDCamera(model, perc_cfg) as camera:

        for index in range(
            args.start_index,
            args.start_index + args.count,
        ):
            randomise_objects(model, data, rng)

            rgb = camera.capture_rgb(data)
            segmentation = camera.capture_segmentation(data)

            image_name = f"sample_{index:05d}.png"
            label_name = f"sample_{index:05d}.txt"

            image_path = image_dir / image_name
            label_path = label_dir / label_name

            if image_path.exists() or label_path.exists():
                raise FileExistsError(
                    f"Sample already exists: {image_name}"
                )

            # Save RGB image
            cv2.imwrite(
                str(image_path),
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            )

            # Generate labels
            label_lines = []

            for geom_id, (class_name, class_id) in CLASSES.items():

                mask = segmentation[:, :, 0] == geom_id

                pixel_count = int(mask.sum())

                if pixel_count == 0:
                    print(
                        f"WARNING: {class_name} not visible "
                        f"in {image_name}"
                    )
                    continue

                label = mask_to_yolo_polygon(
                    mask,
                    class_id,
                )

                if label is not None:
                    label_lines.append(label)

            if len(label_lines) != 3:
                raise RuntimeError(
                    f"Expected 3 labelled objects in {image_name}, "
                    f"got {len(label_lines)}. "
                    "Inspect this scene before accepting the dataset."
                )

            label_path.write_text(
                "\n".join(label_lines) + "\n"
            )

            print(
                f"[{index + 1}] Generated {image_name} "
                f"with {len(label_lines)} labels"
            )

    print("\nDataset generation complete.")
    print(f"Images: {image_dir}")
    print(f"Labels: {label_dir}")


if __name__ == "__main__":
    main()
