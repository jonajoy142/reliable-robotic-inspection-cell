"""Milestone 6 demo: non-AI geometric object localisation and failure-mode checks."""

from __future__ import annotations

import logging
from pathlib import Path
import sys

import mujoco
import numpy as np

_ROOT_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _ROOT_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import (  # noqa: E402
    ForwardKinematics,
    GripperController,
    ObjectManager,
    RobotController,
    load_model,
    load_simulation_config,
)
from perception import (  # noqa: E402
    GeometricLocaliser,
    LocalisationResult,
    RGBDCamera,
    load_perception_config,
)

logger = logging.getLogger(__name__)


def run_object_localisation() -> list[LocalisationResult]:
    """Localise all configured table objects and demonstrate uncertainty checks."""
    sim_cfg = load_simulation_config()
    perc_cfg = load_perception_config()
    model, data = load_model(sim_cfg.model.path)

    fk = ForwardKinematics(model, sim_cfg.model.end_effector_site, sim_cfg.model.joints)
    arm = RobotController(model, data, fk, sim_cfg.model.actuators, sim_cfg.controller)
    gripper = GripperController(model, data, sim_cfg.gripper)
    objects = ObjectManager(
        model,
        data,
        sim_cfg.objects,
        finger_pad_geoms=sim_cfg.gripper.finger_pad_geoms,
        support_geom=sim_cfg.pick_and_place.support_geom,
    )

    arm.set_configuration_deg(perc_cfg.observe_arm_angles_deg)
    gripper.set_configuration_width_m(sim_cfg.gripper.open_width_m)
    mujoco.mj_forward(model, data)

    localiser = GeometricLocaliser(model, perc_cfg)
    results: list[LocalisationResult] = []

    with RGBDCamera(model, perc_cfg) as camera:
        frame = camera.capture_rgbd(data, include_segmentation=True)
        for obj_name, spec in sim_cfg.objects.items():
            # Ground truth is passed strictly for evaluation logging, never estimation.
            gt_xyz = objects.get_pose(obj_name).position_m
            res = localiser.localise_geom(
                frame=frame,
                object_name=obj_name,
                geom_name=spec.geom_name,
                ground_truth_world_m=gt_xyz,
            )
            results.append(res)
            est_list = (
                np.round(res.estimated_center_world_m, 4).tolist()
                if res.estimated_center_world_m is not None
                else None
            )
            logger.info(
                "Object=%s | status=%s | pixels=%d | est=%s | gt=%s | error=%.4f m",
                obj_name,
                res.status.value,
                res.pixel_count,
                est_list,
                np.round(gt_xyz, 4).tolist(),
                res.localisation_error_m if res.localisation_error_m is not None else float("nan"),
            )

        # Explicitly verify out-of-view detection on a temporary modified state.
        saved_pose = objects.get_pose("part_block")
        objects.set_initial_pose("part_block", [3.0, 3.0, 0.375])
        mujoco.mj_forward(model, data)
        oov_frame = camera.capture_rgbd(data, include_segmentation=True)
        oov_res = localiser.localise_geom(
            frame=oov_frame,
            object_name="part_block",
            geom_name=sim_cfg.objects["part_block"].geom_name,
        )
        logger.info(
            "Out-of-view failure check: status=%s valid=%s reason=%s",
            oov_res.status.value,
            oov_res.valid,
            oov_res.reason,
        )
        objects.set_initial_pose("part_block", saved_pose.position_m, saved_pose.quaternion_wxyz)

        # Explicitly verify occlusion detection when arm sits above part_small_block.
        arm.set_configuration_deg(sim_cfg.simulation.initial_angles_deg)
        mujoco.mj_forward(model, data)
        occ_frame = camera.capture_rgbd(data, include_segmentation=True)
        occ_res = localiser.localise_geom(
            frame=occ_frame,
            object_name="part_small_block",
            geom_name=sim_cfg.objects["part_small_block"].geom_name,
        )
        logger.info(
            "Arm-occlusion check on part_small_block: status=%s valid=%s pixels=%d reason=%s",
            occ_res.status.value,
            occ_res.valid,
            occ_res.pixel_count,
            occ_res.reason,
        )

    return results


def main() -> None:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    results = run_object_localisation()
    all_valid = all(r.valid for r in results)
    sys.exit(0 if all_valid else 1)


if __name__ == "__main__":
    main()
