"""Procedural visual defect generator (random positions and crack shapes) for MuJoCo."""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np

DEFECT_SHAPES: tuple[str, ...] = (
    "line",
    "l_shape",
    "cross",
    "branch",
    "chip",
)


@dataclass(frozen=True)
class ComponentDefectSpec:
    """Metadata describing a dynamic part and its visual defect sub-geoms."""

    key: str
    body_name: str
    geom_name: str
    scratch_a_geom: str
    scratch_b_geom: str
    chip_geom: str
    center_z_m: float
    top_z_offset_m: float
    max_xy_offset_m: tuple[float, float]


COMPONENT_DEFECT_SPECS: tuple[ComponentDefectSpec, ...] = (
    ComponentDefectSpec(
        key="block",
        body_name="part_block",
        geom_name="part_block_geom",
        scratch_a_geom="part_block_scratch",
        scratch_b_geom="part_block_scratch_b",
        chip_geom="part_block_chip",
        center_z_m=0.375,
        top_z_offset_m=0.0254,
        max_xy_offset_m=(0.013, 0.010),
    ),
    ComponentDefectSpec(
        key="cylinder",
        body_name="part_cylinder",
        geom_name="part_cylinder_geom",
        scratch_a_geom="part_cylinder_scratch",
        scratch_b_geom="part_cylinder_scratch_b",
        chip_geom="part_cylinder_chip",
        center_z_m=0.380,
        top_z_offset_m=0.0304,
        max_xy_offset_m=(0.009, 0.009),
    ),
    ComponentDefectSpec(
        key="small_block",
        body_name="part_small_block",
        geom_name="part_small_block_geom",
        scratch_a_geom="part_small_block_scratch",
        scratch_b_geom="part_small_block_scratch_b",
        chip_geom="part_small_block_chip",
        center_z_m=0.368,
        top_z_offset_m=0.0184,
        max_xy_offset_m=(0.008, 0.007),
    ),
)

ALL_WORLD_DEFECT_SPECS: tuple[ComponentDefectSpec, ...] = COMPONENT_DEFECT_SPECS + (
    ComponentDefectSpec(
        key="block",
        body_name="part_block_2",
        geom_name="part_block_2_geom",
        scratch_a_geom="part_block_2_scratch",
        scratch_b_geom="part_block_2_scratch_b",
        chip_geom="part_block_2_chip",
        center_z_m=0.375,
        top_z_offset_m=0.0254,
        max_xy_offset_m=(0.013, 0.010),
    ),
    ComponentDefectSpec(
        key="cylinder",
        body_name="part_cylinder_2",
        geom_name="part_cylinder_2_geom",
        scratch_a_geom="part_cylinder_2_scratch",
        scratch_b_geom="part_cylinder_2_scratch_b",
        chip_geom="part_cylinder_2_chip",
        center_z_m=0.380,
        top_z_offset_m=0.0304,
        max_xy_offset_m=(0.009, 0.009),
    ),
    ComponentDefectSpec(
        key="small_block",
        body_name="part_small_block_2",
        geom_name="part_small_block_2_geom",
        scratch_a_geom="part_small_block_2_scratch",
        scratch_b_geom="part_small_block_2_scratch_b",
        chip_geom="part_small_block_2_chip",
        center_z_m=0.368,
        top_z_offset_m=0.0184,
        max_xy_offset_m=(0.008, 0.007),
    ),
)


def free_joint_addresses(model: mujoco.MjModel, body_name: str) -> tuple[int, int]:
    """Return ``(qposadr, dofadr)`` for a dynamic body's freejoint."""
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


def set_body_free_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
    pos_xyz: tuple[float, float, float],
    yaw_rad: float = 0.0,
) -> None:
    """Set a dynamic body's upright `(x, y, z, yaw)` pose and zero velocity."""
    qadr, dadr = free_joint_addresses(model, body_name)
    data.qpos[qadr : qadr + 7] = [
        float(pos_xyz[0]),
        float(pos_xyz[1]),
        float(pos_xyz[2]),
        math.cos(0.5 * yaw_rad),
        0.0,
        0.0,
        math.sin(0.5 * yaw_rad),
    ]
    data.qvel[dadr : dadr + 6] = 0.0


def _z_quat(angle_rad: float) -> np.ndarray:
    return np.array(
        [math.cos(0.5 * angle_rad), 0.0, 0.0, math.sin(0.5 * angle_rad)],
        dtype=float,
    )


def _set_box_geom(
    model: mujoco.MjModel,
    geom_id: int,
    pos_xyz: tuple[float, float, float],
    angle_rad: float,
    half_len: float,
    half_width: float,
    rgba: tuple[float, float, float, float],
) -> None:
    model.geom_pos[geom_id] = pos_xyz
    model.geom_quat[geom_id] = _z_quat(angle_rad)
    model.geom_size[geom_id] = [half_len, half_width, 0.0003]
    model.geom_rgba[geom_id] = rgba


def apply_random_defect(
    model: mujoco.MjModel,
    spec: ComponentDefectSpec,
    rng: np.random.Generator,
    enabled: bool = True,
    shape: str | None = None,
) -> str | None:
    """Configure a random surface crack shape and location on ``spec``.

    Returns the chosen defect shape name, or ``None`` when ``enabled=False``.
    """
    gid_a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, spec.scratch_a_geom)
    gid_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, spec.scratch_b_geom)
    gid_c = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, spec.chip_geom)
    if gid_a < 0 or gid_b < 0 or gid_c < 0:
        raise ValueError(
            f"Missing defect geoms for '{spec.body_name}': "
            f"{spec.scratch_a_geom}, {spec.scratch_b_geom}, {spec.chip_geom}"
        )

    for gid in (gid_a, gid_b, gid_c):
        model.geom_rgba[gid, 3] = 0.0

    if not enabled:
        return None

    chosen = str(rng.choice(DEFECT_SHAPES)) if shape is None else shape
    if chosen not in DEFECT_SHAPES:
        raise ValueError(f"Unknown defect shape: {chosen}")

    max_dx, max_dy = spec.max_xy_offset_m
    if spec.key == "cylinder":
        r = float(rng.uniform(0.0, max_dx * 0.75))
        phi = float(rng.uniform(0.0, 2.0 * math.pi))
        dx, dy = r * math.cos(phi), r * math.sin(phi)
    else:
        dx = float(rng.uniform(-max_dx, max_dx))
        dy = float(rng.uniform(-max_dy, max_dy))

    z = spec.top_z_offset_m
    angle = float(rng.uniform(-math.pi, math.pi))
    shade = float(rng.uniform(0.05, 0.22))
    rgba = (shade, shade * 0.45, shade * 0.45, 1.0)

    scale = 0.78 if spec.key != "block" else 1.0
    len_a = float(rng.uniform(0.0055, 0.0105)) * scale
    wid_a = float(rng.uniform(0.0014, 0.0024)) * scale

    if chosen == "line":
        _set_box_geom(model, gid_a, (dx, dy, z), angle, len_a, wid_a, rgba)
    elif chosen == "l_shape":
        len_b = float(rng.uniform(0.0045, 0.0085)) * scale
        wid_b = float(rng.uniform(0.0014, 0.0022)) * scale
        bend = angle + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(1.1, 1.9))
        end_x = dx + 0.85 * len_a * math.cos(angle)
        end_y = dy + 0.85 * len_a * math.sin(angle)
        bx = end_x + 0.75 * len_b * math.cos(bend)
        by = end_y + 0.75 * len_b * math.sin(bend)
        _set_box_geom(model, gid_a, (dx, dy, z), angle, len_a, wid_a, rgba)
        _set_box_geom(model, gid_b, (bx, by, z), bend, len_b, wid_b, rgba)
    elif chosen == "cross":
        len_b = float(rng.uniform(0.0050, 0.0090)) * scale
        wid_b = float(rng.uniform(0.0014, 0.0022)) * scale
        cross_angle = angle + float(rng.uniform(0.8, 2.2))
        _set_box_geom(model, gid_a, (dx, dy, z), angle, len_a, wid_a, rgba)
        _set_box_geom(model, gid_b, (dx, dy, z), cross_angle, len_b, wid_b, rgba)
    elif chosen == "branch":
        len_b = float(rng.uniform(0.0040, 0.0075)) * scale
        wid_b = float(rng.uniform(0.0013, 0.0020)) * scale
        branch_angle = angle + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.55, 1.05))
        bx = dx + 0.65 * len_b * math.cos(branch_angle)
        by = dy + 0.65 * len_b * math.sin(branch_angle)
        _set_box_geom(model, gid_a, (dx, dy, z), angle, len_a, wid_a, rgba)
        _set_box_geom(model, gid_b, (bx, by, z), branch_angle, len_b, wid_b, rgba)
    else:  # chip
        radius = float(rng.uniform(0.0030, 0.0050)) * scale
        model.geom_pos[gid_c] = (dx, dy, z)
        model.geom_quat[gid_c] = _z_quat(angle)
        model.geom_size[gid_c] = [radius, 0.0003, 0.0]
        model.geom_rgba[gid_c] = rgba

    return chosen
