"""Milestone 6 end-to-end demo: vision-guided geometric localisation + pick-and-place."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

_ROOT_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _ROOT_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import (  # noqa: E402
    CollisionChecker,
    ForwardKinematics,
    GripperController,
    InverseKinematicsSolver,
    ObjectManager,
    PickAndPlaceExecutor,
    PickPlaceResult,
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


@dataclass(frozen=True)
class VisionGuidedPickResult:
    """Combined outcome of geometric camera localisation and physical pick-and-place."""

    success: bool
    object_name: str
    localisation: LocalisationResult
    pick_place: PickPlaceResult | None
    reason: str


def run_vision_guided_pick(
    object_name: str | None = None,
    destination_xy: tuple[float, float] | None = None,
    headless: bool = False,
    max_localisation_error_m: float | None = None,
) -> VisionGuidedPickResult:
    """Observe table via RGB-D camera, localise object, validate bounds, and pick-and-place."""
    sim_cfg = load_simulation_config()
    perc_cfg = load_perception_config()
    target_name = object_name or sim_cfg.pick_and_place.default_target_object
    err_limit_m = (
        perc_cfg.max_localisation_error_m
        if max_localisation_error_m is None
        else float(max_localisation_error_m)
    )

    model, data = load_model(sim_cfg.model.path)
    fk = ForwardKinematics(model, sim_cfg.model.end_effector_site, sim_cfg.model.joints)
    ik = InverseKinematicsSolver.from_config(fk, sim_cfg.ik)
    arm = RobotController(model, data, fk, sim_cfg.model.actuators, sim_cfg.controller)
    gripper = GripperController(model, data, sim_cfg.gripper)
    checker = CollisionChecker.from_config(model, sim_cfg.collision, fk)
    objects = ObjectManager(
        model,
        data,
        sim_cfg.objects,
        finger_pad_geoms=sim_cfg.gripper.finger_pad_geoms,
        support_geom=sim_cfg.pick_and_place.support_geom,
    )
    localiser = GeometricLocaliser(model, perc_cfg)

    arm.set_configuration_deg(sim_cfg.simulation.initial_angles_deg)
    gripper.set_configuration_width_m(sim_cfg.gripper.open_width_m)

    executor = PickAndPlaceExecutor(
        model=model,
        data=data,
        fk=fk,
        ik_solver=ik,
        arm_controller=arm,
        gripper=gripper,
        collision_checker=checker,
        objects=objects,
        config=sim_cfg.pick_and_place,
    )

    def _execute_pipeline(viewer: object | None, realtime: bool) -> VisionGuidedPickResult:
        # 1. Move arm to unobstructed overhead observation configuration.
        obs_move = arm.move_to_rad(
            np.radians(perc_cfg.observe_arm_angles_deg),
            duration_s=1.0,
            viewer=viewer,
            realtime=realtime,
            collision_checker=checker,
            abort_on_collision=True,
        )
        if not obs_move.success:
            raise RuntimeError(f"Failed to move arm to observe pose: {obs_move.reason}")

        # Settle objects briefly on the table before capturing.
        dt = float(model.opt.timestep)
        for _ in range(25):
            mujoco.mj_step(model, data)
            if viewer is not None:
                viewer.sync()
                if realtime:
                    time.sleep(dt)

        # 2. Capture RGB-D + segmentation and localise purely from camera geometry.
        spec = objects.get_spec(target_name)
        gt_xyz = objects.get_pose(target_name).position_m
        with RGBDCamera(model, perc_cfg) as camera:
            frame = camera.capture_rgbd(data, include_segmentation=True)
            loc_res = localiser.localise_geom(
                frame=frame,
                object_name=target_name,
                geom_name=spec.geom_name,
                ground_truth_world_m=gt_xyz,
            )

        if not loc_res.valid or loc_res.estimated_center_world_m is None:
            return VisionGuidedPickResult(
                success=False,
                object_name=target_name,
                localisation=loc_res,
                pick_place=None,
                reason=f"Perception rejected target: {loc_res.reason}",
            )

        if (
            loc_res.localisation_error_m is not None
            and loc_res.localisation_error_m > err_limit_m
        ):
            return VisionGuidedPickResult(
                success=False,
                object_name=target_name,
                localisation=loc_res,
                pick_place=None,
                reason=(
                    f"Localisation error {loc_res.localisation_error_m:.4f}m "
                    f"exceeds threshold {err_limit_m:.4f}m"
                ),
            )

        est_xyz = loc_res.estimated_center_world_m
        grasp_xyz = np.array(
            [est_xyz[0], est_xyz[1], est_xyz[2] + spec.grasp_z_offset_m],
            dtype=float,
        )
        if not sim_cfg.workspace.task_bounds.contains(grasp_xyz):
            return VisionGuidedPickResult(
                success=False,
                object_name=target_name,
                localisation=loc_res,
                pick_place=None,
                reason=f"Camera estimate {np.round(grasp_xyz, 4).tolist()} outside workspace bounds",
            )

        logger.info(
            "Vision localised '%s': est=%s gt=%s error=%.4fm",
            target_name,
            np.round(est_xyz, 4).tolist(),
            np.round(gt_xyz, 4).tolist(),
            loc_res.localisation_error_m if loc_res.localisation_error_m is not None else float("nan"),
        )

        # 3. Execute Milestone 5 pick-and-place using ONLY the camera-estimated coordinates.
        pp_res = executor.execute(
            object_name=target_name,
            destination_xy=destination_xy,
            viewer=viewer,
            realtime=realtime,
            estimated_object_xyz=est_xyz,
        )
        return VisionGuidedPickResult(
            success=pp_res.success,
            object_name=target_name,
            localisation=loc_res,
            pick_place=pp_res,
            reason=pp_res.reason,
        )

    if headless:
        result = _execute_pipeline(viewer=None, realtime=False)
        _log_summary(result)
        return result

    result: VisionGuidedPickResult | None = None
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            result = _execute_pipeline(
                viewer=viewer,
                realtime=sim_cfg.simulation.realtime_sync,
            )
            _log_summary(result)
            logger.info("Vision-guided pick demo complete. Close viewer window to exit.")
            while viewer.is_running():
                mujoco.mj_step(model, data)
                viewer.sync()
                if sim_cfg.simulation.realtime_sync:
                    time.sleep(float(model.opt.timestep))
    except KeyboardInterrupt:
        logger.info("Demonstration interrupted by user; exiting cleanly.")

    if result is None:
        raise RuntimeError("Viewer closed before vision-guided pick completed")
    return result


def _log_summary(result: VisionGuidedPickResult) -> None:
    loc = result.localisation
    est = (
        np.round(loc.estimated_center_world_m, 4).tolist()
        if loc.estimated_center_world_m is not None
        else None
    )
    logger.info(
        "Object=%s | Success=%s | LocStatus=%s | Est=%s | LocErr=%.4fm",
        result.object_name,
        result.success,
        loc.status.value,
        est,
        loc.localisation_error_m if loc.localisation_error_m is not None else float("nan"),
    )
    if result.pick_place is not None and result.pick_place.placement_verification is not None:
        logger.info(
            "  Placement outcome: %s",
            result.pick_place.placement_verification.outcome.value,
        )
    logger.info("  Summary: %s", result.reason)


def main() -> None:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    parser = argparse.ArgumentParser(
        description="Run end-to-end Milestone 6 vision-guided pick-and-place demonstration."
    )
    parser.add_argument(
        "--object",
        default=None,
        choices=("part_block", "part_cylinder", "part_small_block"),
        help="Target dynamic object name.",
    )
    parser.add_argument(
        "--dest",
        nargs=2,
        type=float,
        default=None,
        metavar=("X", "Y"),
        help="Destination XY coordinates on the table in metres.",
    )
    parser.add_argument(
        "--max-error-m",
        type=float,
        default=None,
        help="Maximum allowed camera localisation error before aborting.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening the interactive MuJoCo viewer.",
    )
    args = parser.parse_args()

    dest = (args.dest[0], args.dest[1]) if args.dest is not None else None
    result = run_vision_guided_pick(
        object_name=args.object,
        destination_xy=dest,
        headless=args.headless,
        max_localisation_error_m=args.max_error_m,
    )
    sys.exit(0 if result.success else 1)


if __name__ == "__main__":
    main()
