
"""YOLO-based RGB-D vision-guided pick-and-place demo."""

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
    RGBDCamera,
    load_perception_config,
)

from perception.yolo_localisation import (  # noqa: E402
    YOLOLocalisationResult,
    YOLOLocaliser,
)

logger = logging.getLogger(__name__)

WEIGHTS_PATH = (
    _ROOT_DIR
    / "runs/segment/runs/segment/inspection_v1/weights/best.pt"
)

CLASS_TO_OBJECT = {
    "part_block": "block",
    "part_cylinder": "cylinder",
    "part_small_block": "small_block",
}


@dataclass(frozen=True)
class VisionGuidedPickResult:
    success: bool
    object_name: str
    localisation: YOLOLocalisationResult | None
    localisation_error_m: float | None
    pick_place: PickPlaceResult | None
    reason: str


def run_yolo_vision_guided_pick(
    object_name: str | None = None,
    destination_xy: tuple[float, float] | None = None,
    headless: bool = False,
) -> VisionGuidedPickResult:

    sim_cfg = load_simulation_config()
    perc_cfg = load_perception_config()

    target_name = (
        object_name or sim_cfg.pick_and_place.default_target_object
    )

    if target_name not in CLASS_TO_OBJECT:
        raise ValueError(f"Unsupported object: {target_name}")

    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(
            f"Trained YOLO weights not found: {WEIGHTS_PATH}"
        )

    model, data = load_model(sim_cfg.model.path)

    fk = ForwardKinematics(
        model,
        sim_cfg.model.end_effector_site,
        sim_cfg.model.joints,
    )

    ik = InverseKinematicsSolver.from_config(fk, sim_cfg.ik)

    arm = RobotController(
        model, data, fk, sim_cfg.model.actuators, sim_cfg.controller
    )

    gripper = GripperController(model, data, sim_cfg.gripper)

    checker = CollisionChecker.from_config(
        model, sim_cfg.collision, fk
    )

    objects = ObjectManager(
        model,
        data,
        sim_cfg.objects,
        finger_pad_geoms=sim_cfg.gripper.finger_pad_geoms,
        support_geom=sim_cfg.pick_and_place.support_geom,
    )

    # Load our trained instance-segmentation model.
    localiser = YOLOLocaliser(
        weights_path=WEIGHTS_PATH,
        table_surface_z_m=perc_cfg.table_surface_z_m,
        confidence=0.25,
        device="mps",
        min_object_pixels=perc_cfg.min_object_pixels,
    )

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

    def execute_pipeline(
        viewer: object | None,
        realtime: bool,
    ) -> VisionGuidedPickResult:

        # 1. Move robot to observation position.
        obs_move = arm.move_to_rad(
            np.radians(perc_cfg.observe_arm_angles_deg),
            duration_s=1.0,
            viewer=viewer,
            realtime=realtime,
            collision_checker=checker,
            abort_on_collision=True,
        )

        if not obs_move.success:
            raise RuntimeError(
                f"Failed to reach observation pose: {obs_move.reason}"
            )

        # 2. Allow objects to settle.
        dt = float(model.opt.timestep)

        for _ in range(25):
            mujoco.mj_step(model, data)

            if viewer is not None:
                viewer.sync()

                if realtime:
                    time.sleep(dt)

        # 3. Capture RGB-D WITHOUT simulator segmentation.
        with RGBDCamera(model, perc_cfg) as camera:
            frame = camera.capture_rgbd(
                data,
                include_segmentation=False,
            )

        if frame.segmentation is not None:
            raise RuntimeError(
                "Unexpected simulator segmentation in YOLO pipeline"
            )

        logger.info("Captured RGB-D image: %s", frame.rgb.shape)

        # 4. Run YOLO segmentation and estimate 3D positions.
        localisation_results = localiser.localise(frame)

        expected_class = CLASS_TO_OBJECT[target_name]

        target_result = next(
            (
                result
                for result in localisation_results
                if result.class_name == expected_class
            ),
            None,
        )

        if target_result is None:
            return VisionGuidedPickResult(
                success=False,
                object_name=target_name,
                localisation=None,
                localisation_error_m=None,
                pick_place=None,
                reason=f"YOLO did not detect {expected_class}",
            )

        if (
            not target_result.valid
            or target_result.estimated_center_world_m is None
        ):
            return VisionGuidedPickResult(
                success=False,
                object_name=target_name,
                localisation=target_result,
                localisation_error_m=None,
                pick_place=None,
                reason=f"YOLO localisation rejected: {target_result.reason}",
            )

        # This is the position used by the robot.
        estimated_xyz = target_result.estimated_center_world_m

        # 5. Validate the grasp target against workspace limits.
        spec = objects.get_spec(target_name)

        grasp_xyz = np.array(
            [
                estimated_xyz[0],
                estimated_xyz[1],
                estimated_xyz[2] + spec.grasp_z_offset_m,
            ],
            dtype=float,
        )

        if not sim_cfg.workspace.task_bounds.contains(grasp_xyz):
            return VisionGuidedPickResult(
                success=False,
                object_name=target_name,
                localisation=target_result,
                localisation_error_m=None,
                pick_place=None,
                reason="YOLO estimate is outside workspace bounds",
            )

        # Ground truth is used ONLY for evaluation, never for grasp targeting.
        ground_truth_xyz = objects.get_pose(target_name).position_m.copy()

        localisation_error = float(
            np.linalg.norm(estimated_xyz - ground_truth_xyz)
        )

        logger.info(
            "YOLO detected %s | Confidence: %.3f",
            expected_class,
            target_result.confidence,
        )

        logger.info(
            "YOLO estimated position: %s",
            np.round(estimated_xyz, 4).tolist(),
        )

        logger.info(
            "Ground truth (evaluation only): %s | Error: %.4fm",
            np.round(ground_truth_xyz, 4).tolist(),
            localisation_error,
        )

        # 6. Execute pick-and-place using YOLO's estimated position.
        pick_result = executor.execute(
            object_name=target_name,
            destination_xy=destination_xy,
            viewer=viewer,
            realtime=realtime,
            estimated_object_xyz=estimated_xyz,
        )

        return VisionGuidedPickResult(
            success=pick_result.success,
            object_name=target_name,
            localisation=target_result,
            localisation_error_m=localisation_error,
            pick_place=pick_result,
            reason=pick_result.reason,
        )

    if headless:
        result = execute_pipeline(viewer=None, realtime=False)
        log_summary(result)
        return result

    result = None

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            result = execute_pipeline(
                viewer=viewer,
                realtime=sim_cfg.simulation.realtime_sync,
            )

            log_summary(result)

            while viewer.is_running():
                mujoco.mj_step(model, data)
                viewer.sync()

                if sim_cfg.simulation.realtime_sync:
                    time.sleep(float(model.opt.timestep))

    except KeyboardInterrupt:
        logger.info("Demo interrupted.")

    if result is None:
        raise RuntimeError("Viewer closed before execution completed")

    return result


def log_summary(result: VisionGuidedPickResult) -> None:

    logger.info(
        "Object=%s | Success=%s | Localisation error=%s",
        result.object_name,
        result.success,
        (
            f"{result.localisation_error_m:.4f}m"
            if result.localisation_error_m is not None
            else "N/A"
        ),
    )

    if result.localisation is not None:
        logger.info(
            "YOLO confidence: %.3f",
            result.localisation.confidence,
        )

    if (
        result.pick_place is not None
        and result.pick_place.placement_verification is not None
    ):
        logger.info(
            "Placement: %s",
            result.pick_place.placement_verification.outcome.value,
        )

    logger.info("Result: %s", result.reason)


def main() -> None:

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="YOLO RGB-D vision-guided robotic pick-and-place"
    )

    parser.add_argument(
        "--object",
        default=None,
        choices=(
            "part_block",
            "part_cylinder",
            "part_small_block",
        ),
    )

    parser.add_argument(
        "--dest",
        nargs=2,
        type=float,
        default=None,
        metavar=("X", "Y"),
    )

    parser.add_argument(
        "--headless",
        action="store_true",
    )

    args = parser.parse_args()

    destination = (
        (args.dest[0], args.dest[1])
        if args.dest is not None
        else None
    )

    result = run_yolo_vision_guided_pick(
        object_name=args.object,
        destination_xy=destination,
        headless=args.headless,
    )

    sys.exit(0 if result.success else 1)


if __name__ == "__main__":
    main()
