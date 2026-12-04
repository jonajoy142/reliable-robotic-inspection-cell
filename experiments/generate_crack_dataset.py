
"""Generate a labelled RGB dataset for simulated crack inspection."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

import cv2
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

logger = logging.getLogger(__name__)

DATASET_DIR = ROOT_DIR / "datasets" / "inspection" / "crack_v1"

# Dataset split sizes per class.
SPLITS = {
    "train": 200,
    "val": 50,
    "test": 50,
}

# Safe variation around the original block position.
X_RANGE = (0.49, 0.55)
Y_RANGE = (0.12, 0.20)
YAW_RANGE = (-np.pi, np.pi)


def set_block_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rng: np.random.Generator,
) -> None:
    """Randomise the free-joint pose of the red block."""

    body_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        "part_block",
    )

    if body_id < 0:
        raise ValueError("Could not find body: part_block")

    joint_count = model.body_jntnum[body_id]
    joint_start = model.body_jntadr[body_id]

    free_joint_id = -1

    for joint_id in range(joint_start, joint_start + joint_count):
        if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
            free_joint_id = joint_id
            break

    if free_joint_id < 0:
        raise ValueError(
            "part_block must have a free joint to randomise its pose"
        )

    x = rng.uniform(*X_RANGE)
    y = rng.uniform(*Y_RANGE)
    yaw = rng.uniform(*YAW_RANGE)

    # MuJoCo free-joint quaternion order: w, x, y, z.
    quaternion = np.array([
        np.cos(yaw / 2),
        0.0,
        0.0,
        np.sin(yaw / 2),
    ])

    qpos_address = model.jnt_qposadr[free_joint_id]
    dof_address = model.jnt_dofadr[free_joint_id]

    data.qpos[qpos_address:qpos_address + 7] = [
        x, y, 0.375, *quaternion
    ]

    data.qvel[dof_address:dof_address + 6] = 0.0

    mujoco.mj_forward(model, data)

def crop_component(
    rgb: np.ndarray,
    segmentation: np.ndarray,
    component_geom_id: int,
    scratch_geom_id: int,
) -> np.ndarray:
    """Extract a square RGB crop containing the block and scratch."""

    # Combine the block and its visual-only scratch masks.
    mask = np.isin(
        segmentation[..., 0],
        [component_geom_id, scratch_geom_id],
    )

    ys, xs = np.where(mask)

    if len(xs) == 0:
        raise RuntimeError(
            "Block not found in segmentation image"
        )

    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    # Create a square crop with some surrounding context.
    center_x = (x_min + x_max) // 2
    center_y = (y_min + y_max) // 2

    side = max(x_max - x_min + 1, y_max - y_min + 1)
    side = int(side * 1.5)

    half = side // 2

    height, width = rgb.shape[:2]

    left = max(0, center_x - half)
    right = min(width, center_x + half)
    top = max(0, center_y - half)
    bottom = min(height, center_y + half)

    crop = rgb[top:bottom, left:right]

    if crop.size == 0:
        raise RuntimeError("Empty component crop")

    # Square resize for consistent CNN input.
    crop = cv2.resize(
        crop,
        (224, 224),
        interpolation=cv2.INTER_AREA,
    )

    return crop


def generate_dataset(
    seed: int = 42,
) -> None:

    rng = np.random.default_rng(seed)

    sim_cfg = load_simulation_config()
    perc_cfg = load_perception_config()

    model, data = load_model(sim_cfg.model.path)

    # Locate the visual-only scratch.
    scratch_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "part_block_scratch",
    )

    if scratch_id < 0:
        raise ValueError("Could not find geom: part_block_scratch")
    
    block_geom_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_GEOM,
    "part_block_geom",
)

    if block_geom_id < 0:
        raise ValueError("Could not find geom: part_block_geom")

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

    arm.set_configuration_deg(
        perc_cfg.observe_arm_angles_deg
    )

    gripper.set_configuration_width_m(
        sim_cfg.gripper.open_width_m
    )

    mujoco.mj_forward(model, data)

    total = sum(SPLITS.values()) * 2
    completed = 0

    with RGBDCamera(model, perc_cfg) as camera:

        for split, count in SPLITS.items():

            for condition in ("normal", "crack"):

                output_dir = (
                    DATASET_DIR / split / condition
                )
                output_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                # Scratch hidden for normal, visible for crack.
                model.geom_rgba[scratch_id, 3] = (
                    0.0 if condition == "normal" else 1.0
                )

                for index in range(count):

                    set_block_pose(model, data, rng)

                    frame = camera.capture_rgbd(
                        data,
                        include_segmentation=True,
                    )

                    crop = crop_component(
                        frame.rgb,
                        frame.segmentation,
                        block_geom_id,
                        scratch_id,
                    )

                    bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)

                    filename = (
                        f"{condition}_{index:04d}.png"
                    )

                    image_path = output_dir / filename

                    if not cv2.imwrite(
                        str(image_path),
                        bgr,
                    ):
                        raise OSError(
                            f"Could not save {image_path}"
                        )

                    completed += 1

                logger.info(
                    "%s/%s: saved %d images",
                    split,
                    condition,
                    count,
                )

    logger.info(
        "Dataset generation complete: %d images at %s",
        completed,
        DATASET_DIR,
    )


def main() -> None:

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Generate simulated crack inspection dataset"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    generate_dataset(seed=args.seed)


if __name__ == "__main__":
    main()
