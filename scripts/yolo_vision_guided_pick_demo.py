
"""YOLO-based RGB-D vision-guided pick-and-place demo."""

from __future__ import annotations
import cv2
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
    ALL_WORLD_DEFECT_SPECS,
    DEFECT_SHAPES,
    RGBDCamera,
    apply_random_defect,
    load_perception_config,
)
from perception.crack_inspector import CrackInspector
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
    "part_block_2": "block",
    "part_cylinder_2": "cylinder",
    "part_small_block_2": "small_block",
}

TABLE_X_RANGE = (0.34, 0.68)
TABLE_Y_RANGE = (-0.26, 0.10)
MIN_OBJECT_SEPARATION_M = 0.092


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


def randomise_world_scene(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rng: np.random.Generator,
) -> dict[str, str | None]:
    """Sample non-overlapping part poses and mixed random defect shapes/locations."""
    placed_xy: list[tuple[float, float]] = []
    defective_flags = np.array([True, True, True, False, False, False], dtype=bool)
    rng.shuffle(defective_flags)

    defect_map: dict[str, str | None] = {}
    for spec, is_defective in zip(ALL_WORLD_DEFECT_SPECS, defective_flags, strict=True):
        qadr, dadr = _free_joint_qadr_dadr(model, spec.body_name)
        for _ in range(300):
            x = float(rng.uniform(*TABLE_X_RANGE))
            y = float(rng.uniform(*TABLE_Y_RANGE))
            if all(np.hypot(x - px, y - py) >= MIN_OBJECT_SEPARATION_M for px, py in placed_xy):
                break
        else:
            raise RuntimeError(f"Failed to sample non-overlapping pose for {spec.body_name}")

        placed_xy.append((x, y))
        yaw = float(rng.uniform(-np.pi, np.pi))
        data.qpos[qadr : qadr + 7] = [
            x,
            y,
            spec.center_z_m,
            np.cos(yaw / 2.0),
            0.0,
            0.0,
            np.sin(yaw / 2.0),
        ]
        data.qvel[dadr : dadr + 6] = 0.0

        shape = str(rng.choice(DEFECT_SHAPES)) if is_defective else None
        defect_map[spec.body_name] = apply_random_defect(
            model,
            spec,
            rng,
            enabled=bool(is_defective),
            shape=shape,
        )

    mujoco.mj_forward(model, data)
    return defect_map


@dataclass(frozen=True)
class VisionGuidedPickResult:
    success: bool
    object_name: str
    localisation: YOLOLocalisationResult | None
    localisation_error_m: float | None
    pick_place: PickPlaceResult | None
    reason: str

def extract_component_crop(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    padding_scale: float = 1.5,
) -> np.ndarray:
    """Extract a padded square component crop using the YOLO mask."""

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

def run_yolo_vision_guided_pick(
    object_name: str | None = None,
    destination_xy: tuple[float, float] | None = None,
    headless: bool = False,
    randomise: bool = False,
    seed: int | None = None,
) -> VisionGuidedPickResult:

    sim_cfg = load_simulation_config()
    perc_cfg = load_perception_config()

    target_names = (
        [object_name] if object_name else list(CLASS_TO_OBJECT.keys())
    )

    for name in target_names:
        if name not in CLASS_TO_OBJECT:
            raise ValueError(f"Unsupported object: {name}")

    processed_objects: set[str] = set()
    bin_slot_offsets = ((0.0, 0.062), (0.0, 0.0), (0.0, -0.062))
    bin_counts: dict[str, int] = {"PASS": 0, "DEFECT": 0, "UNCERTAIN": 0}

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
    if randomise:
        rng = np.random.default_rng(seed)
        defect_map = randomise_world_scene(model, data, rng)
        logger.info("Randomised scene defects (ground truth): %s", defect_map)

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
    inspector = CrackInspector()

    def observe_and_localise(
        viewer: object | None,
        realtime: bool,
    ) -> tuple[np.ndarray, list[tuple[str, YOLOLocalisationResult]]]:
        """Move to observation pose once and detect all unprocessed target parts."""
        # 1. Move robot once to observation position.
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

        # 4. Run YOLO segmentation once for all target objects.
        localisation_results = localiser.localise(frame)

        available: list[tuple[str, YOLOLocalisationResult]] = []
        matched_names: set[str] = set()
        for class_name in dict.fromkeys(CLASS_TO_OBJECT[n] for n in target_names):
            candidates = [
                n
                for n in target_names
                if n not in processed_objects
                and n not in matched_names
                and CLASS_TO_OBJECT[n] == class_name
            ]
            if not candidates:
                continue
            class_results = sorted(
                [
                    result
                    for result in localisation_results
                    if result.class_name == class_name
                    and result.valid
                    and result.estimated_center_world_m is not None
                ],
                key=lambda r: r.confidence,
                reverse=True,
            )
            for result in class_results:
                remaining = [n for n in candidates if n not in matched_names]
                if not remaining:
                    break
                est_xy = result.estimated_center_world_m[:2]
                best_name = min(
                    remaining,
                    key=lambda n: float(
                        np.linalg.norm(est_xy - objects.get_pose(n).position_m[:2])
                    ),
                )
                matched_names.add(best_name)
                available.append((best_name, result))

        return frame.rgb, available

    def sort_detected_object(
        image_rgb: np.ndarray,
        target_name: str,
        target_result: YOLOLocalisationResult,
        viewer: object | None,
        realtime: bool,
    ) -> VisionGuidedPickResult:
        """Inspect and sort one already-localised target object."""
        # This is the position used by the robot.
        assert target_result.estimated_center_world_m is not None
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
            target_result.class_name,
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
        # Inspect the detected component using its existing YOLO mask.
        crop_rgb = extract_component_crop(
            image_rgb,
            target_result.mask,
            padding_scale=1.5,
        )

        inspection_result = inspector.inspect(crop_rgb)

        decision = inspection_result.decision

        print("\n========== INSPECTION RESULT ==========")
        print(f"Normal probability: {inspection_result.normal_probability:.4f}")
        print(f"Crack probability:  {inspection_result.crack_probability:.4f}")
        print(f"Decision:           {decision}")
        print("=======================================")

        # Select the corresponding physical sorting bin.
        SORT_DESTINATIONS = {
            "PASS": (0.27, 0.30),
            "DEFECT": (0.45, 0.30),
            "UNCERTAIN": (0.63, 0.30),
        }

        if decision not in SORT_DESTINATIONS:
            raise ValueError(f"Unknown inspection decision: {decision}")

        if destination_xy is None:
            bx, by = SORT_DESTINATIONS[decision]
            slot_idx = bin_counts[decision] % len(bin_slot_offsets)
            dx, dy = bin_slot_offsets[slot_idx]
            bin_counts[decision] += 1
            selected_destination_xy = (bx + dx, by + dy)
        else:
            selected_destination_xy = destination_xy

        print(f"Sorting destination: {selected_destination_xy}")

        # 6. Execute pick-and-place using YOLO's estimated position.
        pick_result = executor.execute(
            object_name=target_name,
            destination_xy=selected_destination_xy,
            viewer=viewer,
            realtime=realtime,
            estimated_object_xyz=estimated_xyz,
        )

        if pick_result.success:
            processed_objects.add(target_name)

        return VisionGuidedPickResult(
            success=pick_result.success,
            object_name=target_name,
            localisation=target_result,
            localisation_error_m=localisation_error,
            pick_place=pick_result,
            reason=pick_result.reason,
        )

    def run_sequence(
        viewer: object | None,
        realtime: bool,
    ) -> VisionGuidedPickResult:
        image_rgb, planned_targets = observe_and_localise(viewer=viewer, realtime=realtime)
        if not planned_targets:
            return VisionGuidedPickResult(
                success=False,
                object_name=target_names[0],
                localisation=None,
                localisation_error_m=None,
                pick_place=None,
                reason="YOLO did not detect any unprocessed target objects",
            )

        results: list[VisionGuidedPickResult] = []
        for target_name, target_result in planned_targets:
            step_result = sort_detected_object(
                image_rgb=image_rgb,
                target_name=target_name,
                target_result=target_result,
                viewer=viewer,
                realtime=realtime,
            )
            results.append(step_result)
            log_summary(step_result)
            if not step_result.success:
                return step_result

        return results[-1]

    if headless:
        return run_sequence(viewer=None, realtime=False)

    result = None

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            result = run_sequence(
                viewer=viewer,
                realtime=sim_cfg.simulation.realtime_sync,
            )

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
        choices=tuple(CLASS_TO_OBJECT.keys()),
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

    parser.add_argument(
        "--randomise",
        action="store_true",
        help="Randomise part poses plus defect shapes and locations",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed when --randomise is enabled",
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
        randomise=args.randomise,
        seed=args.seed,
    )

    sys.exit(0 if result.success else 1)


if __name__ == "__main__":
    main()
