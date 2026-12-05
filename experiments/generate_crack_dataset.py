"""Generate a multi-component labelled RGB ROI dataset for simulated crack inspection."""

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
from perception import (  # noqa: E402
    ALL_WORLD_DEFECT_SPECS,
    COMPONENT_DEFECT_SPECS,
    ComponentDefectSpec,
    DEFECT_SHAPES,
    RGBDCamera,
    apply_random_defect,
    load_perception_config,
)

logger = logging.getLogger(__name__)

DATASET_DIR = ROOT_DIR / "datasets" / "inspection" / "crack_v1"

# Dataset split sizes per condition per component (3 components -> 1,800 images total).
SPLITS = {
    "train": 200,
    "val": 50,
    "test": 50,
}

# Safe open table zone away from sorting bins (Y >= 0.17).
X_RANGE = (0.34, 0.68)
Y_RANGE = (-0.26, 0.10)
YAW_RANGE = (-np.pi, np.pi)
MIN_SEPARATION_M = 0.09


def _free_joint_qadr_dadr(model: mujoco.MjModel, body_name: str) -> tuple[int, int]:
    """Return `(qposadr, dofadr)` for a body's freejoint."""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"Could not find body: {body_name}")
    joint_start = model.body_jntadr[body_id]
    joint_count = model.body_jntnum[body_id]
    free_joint_id = next(
        (
            jid
            for jid in range(joint_start, joint_start + joint_count)
            if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE
        ),
        -1,
    )
    if free_joint_id < 0:
        raise ValueError(f"{body_name} must have a free joint")
    return int(model.jnt_qposadr[free_joint_id]), int(model.jnt_dofadr[free_joint_id])


def park_extra_bodies(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Move secondary world parts off-table so single-instance crops stay unoccluded."""
    primary_bodies = {spec.body_name for spec in COMPONENT_DEFECT_SPECS}
    extra_specs = [
        spec for spec in ALL_WORLD_DEFECT_SPECS if spec.body_name not in primary_bodies
    ]
    for idx, spec in enumerate(extra_specs):
        qadr, dadr = _free_joint_qadr_dadr(model, spec.body_name)
        data.qpos[qadr : qadr + 7] = [-1.2 - 0.25 * idx, -1.2, spec.center_z_m, 1.0, 0.0, 0.0, 0.0]
        data.qvel[dadr : dadr + 6] = 0.0
    mujoco.mj_forward(model, data)


def randomise_all_components(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rng: np.random.Generator,
) -> None:
    """Randomise non-overlapping upright poses for the three primary table components."""
    placed_xy: list[tuple[float, float]] = []

    for comp in COMPONENT_DEFECT_SPECS:
        qadr, dadr = _free_joint_qadr_dadr(model, comp.body_name)

        for _ in range(200):
            x = float(rng.uniform(*X_RANGE))
            y = float(rng.uniform(*Y_RANGE))
            if all(np.hypot(x - px, y - py) >= MIN_SEPARATION_M for px, py in placed_xy):
                break
        else:
            raise RuntimeError(f"Failed to sample non-overlapping pose for {comp.body_name}")

        placed_xy.append((x, y))
        yaw = float(rng.uniform(*YAW_RANGE))
        data.qpos[qadr : qadr + 7] = [
            x,
            y,
            comp.center_z_m,
            np.cos(yaw / 2.0),
            0.0,
            0.0,
            np.sin(yaw / 2.0),
        ]
        data.qvel[dadr : dadr + 6] = 0.0

    mujoco.mj_forward(model, data)


def crop_component(
    rgb: np.ndarray,
    segmentation: np.ndarray,
    geom_ids: list[int],
) -> np.ndarray:
    """Extract a 1.5x padded square RGB crop resized to 224x224."""
    mask = np.isin(segmentation[..., 0], geom_ids)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise RuntimeError(f"Component geoms {geom_ids} not found in segmentation")

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    center_x = (x_min + x_max) // 2
    center_y = (y_min + y_max) // 2

    side = int(max(x_max - x_min + 1, y_max - y_min + 1) * 1.5)
    half = side // 2
    height, width = rgb.shape[:2]

    left = max(0, center_x - half)
    right = min(width, center_x + half)
    top = max(0, center_y - half)
    bottom = min(height, center_y + half)

    crop = rgb[top:bottom, left:right]
    if crop.size == 0:
        raise RuntimeError("Empty component crop")

    return cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)


def _component_geom_ids(model: mujoco.MjModel, spec: ComponentDefectSpec) -> list[int]:
    names = (spec.geom_name, spec.scratch_a_geom, spec.scratch_b_geom, spec.chip_geom)
    ids = [int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)) for name in names]
    if any(gid < 0 for gid in ids):
        raise ValueError(f"Missing geoms for {spec.body_name}: {list(zip(names, ids))}")
    return ids


def generate_dataset(seed: int = 42) -> None:
    """Generate balanced normal/crack crops with varied crack shapes and locations."""
    rng = np.random.default_rng(seed)

    sim_cfg = load_simulation_config()
    perc_cfg = load_perception_config()
    model, data = load_model(sim_cfg.model.path)

    geom_ids = {comp.key: _component_geom_ids(model, comp) for comp in COMPONENT_DEFECT_SPECS}

    fk = ForwardKinematics(model, sim_cfg.model.end_effector_site, sim_cfg.model.joints)
    arm = RobotController(model, data, fk, sim_cfg.model.actuators, sim_cfg.controller)
    gripper = GripperController(model, data, sim_cfg.gripper)

    arm.set_configuration_deg(perc_cfg.observe_arm_angles_deg)
    gripper.set_configuration_width_m(sim_cfg.gripper.open_width_m)
    park_extra_bodies(model, data)

    # Clear stale images so old single-shape datasets do not mix.
    for split in SPLITS:
        for condition in ("normal", "crack"):
            folder = DATASET_DIR / split / condition
            folder.mkdir(parents=True, exist_ok=True)
            for old_png in folder.glob("*.png"):
                old_png.unlink()

    completed = 0
    with RGBDCamera(model, perc_cfg) as camera:
        for split, count in SPLITS.items():
            for condition in ("normal", "crack"):
                output_dir = DATASET_DIR / split / condition
                for comp in COMPONENT_DEFECT_SPECS:
                    # Reset every defect sub-geom before generating this component/condition.
                    for other in ALL_WORLD_DEFECT_SPECS:
                        apply_random_defect(model, other, rng, enabled=False)

                    comp_gids = geom_ids[comp.key]
                    for index in range(count):
                        if condition == "crack":
                            shape = DEFECT_SHAPES[index % len(DEFECT_SHAPES)]
                            apply_random_defect(model, comp, rng, enabled=True, shape=shape)
                        else:
                            apply_random_defect(model, comp, rng, enabled=False)

                        randomise_all_components(model, data, rng)
                        frame = camera.capture_rgbd(data, include_segmentation=True)
                        crop = crop_component(frame.rgb, frame.segmentation, comp_gids)
                        bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
                        image_path = output_dir / f"{condition}_{comp.key}_{index:04d}.png"
                        if not cv2.imwrite(str(image_path), bgr):
                            raise OSError(f"Could not save {image_path}")
                        completed += 1

                logger.info(
                    "%s/%s: saved %d images (%d per component)",
                    split,
                    condition,
                    count * len(COMPONENT_DEFECT_SPECS),
                    count,
                )

    logger.info("Dataset generation complete: %d images at %s", completed, DATASET_DIR)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(
        description="Generate multi-component simulated crack inspection dataset"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_dataset(seed=args.seed)


if __name__ == "__main__":
    main()
