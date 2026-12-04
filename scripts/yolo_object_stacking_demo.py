
"""YOLO-guided sequential object stacking in MuJoCo."""

from __future__ import annotations

import logging
from pathlib import Path
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manipulation import (
    CollisionChecker,
    ForwardKinematics,
    GripperController,
    InverseKinematicsSolver,
    ObjectManager,
    PickAndPlaceExecutor,
    RobotController,
    load_model,
    load_simulation_config,
)

from perception import RGBDCamera, load_perception_config
from perception.yolo_localisation import YOLOLocaliser


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

WEIGHTS = (
    ROOT
    / "runs/segment/runs/segment/inspection_v1/weights/best.pt"
)

# Bottom-to-top stacking order.
STACK_ORDER = [
    ("part_block", "block"),
    ("part_cylinder", "cylinder"),
    ("part_small_block", "small_block"),
]

# Centre of the stacking location.
STACK_X = 0.48
STACK_Y = -0.15


def step_physics(model, data, steps, viewer, realtime):
    """Advance simulation and update viewer."""

    dt = float(model.opt.timestep)

    for _ in range(steps):
        if viewer is not None and not viewer.is_running():
            raise RuntimeError("Viewer closed during stacking")

        mujoco.mj_step(model, data)

        if viewer is not None:
            viewer.sync()

        if realtime:
            time.sleep(dt)


def move_ee(executor, target, sim, viewer):
    """Move end effector with existing IK and collision validation."""

    ok, reason = executor._move_ee_to(
        target_xyz=target,
        duration_s=sim.pick_and_place.move_duration_s,
        viewer=viewer,
        realtime=sim.simulation.realtime_sync,
    )

    if not ok:
        raise RuntimeError(reason)


def check_support_contact(model, data, object_geom, support_geom):
    """Check actual physical contact between two MuJoCo geometries."""

    object_id = model.geom(object_geom).id
    support_id = model.geom(support_geom).id

    for index in range(data.ncon):
        contact = data.contact[index]

        if {
            contact.geom1,
            contact.geom2,
        } == {object_id, support_id}:
            return True

    return False


def detect_all_objects(localiser, model, data, perception, objects, stack_order):
    """Capture one RGB-D frame and estimate centres for all target objects."""

    with RGBDCamera(model, perception) as rgbd_camera:
        frame = rgbd_camera.capture_rgbd(
            data,
            include_segmentation=False,
        )

    if frame.segmentation is not None:
        raise RuntimeError("Simulator segmentation must not be used")

    results = localiser.localise(frame)
    estimated_centers: dict[str, np.ndarray] = {}

    for object_name, class_name in stack_order:
        spec = objects.get_spec(object_name)
        matching = [
            result
            for result in results
            if result.class_name == class_name and result.valid and result.estimated_surface_world_m is not None
        ]
        detection = max(matching, key=lambda r: r.confidence) if matching else None

        if detection is None or detection.estimated_surface_world_m is None:
            raise RuntimeError(
                f"YOLO could not localise {object_name}"
            )

        # For an upright object resting on a support:
        # centre Z = visible top-surface Z - object half-height.
        surface = detection.estimated_surface_world_m
        estimated_center = np.array(
            [
                surface[0],
                surface[1],
                surface[2] - spec.half_height_m,
            ],
            dtype=float,
        )
        estimated_centers[object_name] = estimated_center

        logger.info(
            "YOLO detected %s | confidence=%.3f | estimated centre=%s",
            class_name,
            detection.confidence,
            np.round(estimated_center, 4).tolist(),
        )

    return estimated_centers


def run_stacking(model, data, viewer):
    """Run sequential YOLO-guided stacking."""

    if not WEIGHTS.is_file():
        raise FileNotFoundError(
            f"YOLO weights not found: {WEIGHTS}"
        )

    sim = load_simulation_config()
    perception = load_perception_config()

    fk = ForwardKinematics(
        model,
        sim.model.end_effector_site,
        sim.model.joints,
    )

    ik = InverseKinematicsSolver.from_config(
        fk,
        sim.ik,
    )

    arm = RobotController(
        model,
        data,
        fk,
        sim.model.actuators,
        sim.controller,
    )

    gripper = GripperController(
        model,
        data,
        sim.gripper,
    )

    collision = CollisionChecker.from_config(
        model,
        sim.collision,
        fk,
    )

    objects = ObjectManager(
        model,
        data,
        sim.objects,
        finger_pad_geoms=sim.gripper.finger_pad_geoms,
        support_geom=sim.pick_and_place.support_geom,
    )

    executor = PickAndPlaceExecutor(
        model=model,
        data=data,
        fk=fk,
        ik_solver=ik,
        arm_controller=arm,
        gripper=gripper,
        collision_checker=collision,
        objects=objects,
        config=sim.pick_and_place,
    )

    localiser = YOLOLocaliser(
        weights_path=WEIGHTS,
        table_surface_z_m=perception.table_surface_z_m,
        confidence=0.25,
        device="mps",
        min_object_pixels=perception.min_object_pixels,
    )

    realtime = sim.simulation.realtime_sync

    # Initialise robot.
    arm.set_configuration_deg(
        sim.simulation.initial_angles_deg
    )

    gripper.set_configuration_width_m(
        sim.gripper.open_width_m
    )

    # Initially, the first object rests on the table.
    support_geom = sim.pick_and_place.support_geom
    support_top_z = sim.pick_and_place.table_surface_z_m
    support_xy = np.array([STACK_X, STACK_Y], dtype=float)

    # Move once to the camera observation pose and detect all target objects up front.
    observation = arm.move_to_rad(
        np.radians(perception.observe_arm_angles_deg),
        duration_s=1.0,
        viewer=viewer,
        realtime=realtime,
        collision_checker=collision,
        abort_on_collision=True,
    )
    if not observation.success:
        raise RuntimeError(
            f"Observation movement failed: {observation.reason}"
        )

    step_physics(model, data, 25, viewer, realtime)
    estimated_centers = detect_all_objects(
        localiser,
        model,
        data,
        perception,
        objects,
        STACK_ORDER,
    )

    completed = []

    for object_name, class_name in STACK_ORDER:

        logger.info("--------------------------------------")
        logger.info("Starting stacking operation: %s", object_name)

        spec = objects.get_spec(object_name)
        estimated_xyz = estimated_centers[object_name]

        # 3. Keep ground truth separate for physical verification.
        initial_pose = objects.get_pose(object_name)
        initial_z = float(initial_pose.position_m[2])

        # 4. Calculate grasp and approach positions.
        grasp_xyz = np.array(
            [
                estimated_xyz[0],
                estimated_xyz[1],
                estimated_xyz[2] + spec.grasp_z_offset_m,
            ],
            dtype=float,
        )

        approach_xyz = grasp_xyz.copy()

        approach_xyz[2] += sim.pick_and_place.approach_height_m

        # 5. Open gripper and approach.
        open_result = gripper.open(
            viewer=viewer,
            realtime=realtime,
        )

        if open_result.aborted:
            raise RuntimeError(open_result.reason)

        move_ee(
            executor,
            approach_xyz,
            sim,
            viewer,
        )

        # 6. Descend to grasp.
        move_ee(
            executor,
            grasp_xyz,
            sim,
            viewer,
        )

        close_result = gripper.close(
            viewer=viewer,
            realtime=realtime,
        )

        if close_result.aborted:
            raise RuntimeError(close_result.reason)

        step_physics(
            model,
            data,
            sim.pick_and_place.grasp_settle_steps,
            viewer,
            realtime,
        )

        # 7. Lift object above its current support.
        lift_z = max(
            sim.pick_and_place.table_surface_z_m
            + sim.pick_and_place.lift_height_m,
            support_top_z
            + spec.half_height_m
            + sim.pick_and_place.approach_height_m,
        )

        lift_xyz = np.array(
            [
                grasp_xyz[0],
                grasp_xyz[1],
                lift_z,
            ],
            dtype=float,
        )

        move_ee(
            executor,
            lift_xyz,
            sim,
            viewer,
        )

        # 8. Independently verify grasp.
        grasp_result = executor.grasp_verifier.verify(
            object_name,
            initial_object_z_m=initial_z,
            expect_lifted=True,
        )

        logger.info(
            "Grasp verification: %s",
            grasp_result.reason,
        )

        if not grasp_result.is_grasped:
            raise RuntimeError(
                f"Grasp verification failed: {object_name}"
            )

        # 9. Calculate the next stacking height.
        # The support top is the table or the previous object's top.
        place_center_z = (
            support_top_z + spec.half_height_m
        )
        # Use a gentle 1 mm clearance when stacking onto another part so
        # small parts do not tip off narrow top faces on release.
        release_clearance_m = (
            0.001
            if support_geom != sim.pick_and_place.support_geom
            else sim.pick_and_place.place_clearance_m
        )

        place_xyz = np.array(
            [
                support_xy[0],
                support_xy[1],
                place_center_z
                + spec.grasp_z_offset_m
                + release_clearance_m,
            ],
            dtype=float,
        )

        place_approach = place_xyz.copy()

        place_approach[2] += (
            sim.pick_and_place.approach_height_m
        )

        # 10. Move above the existing stack.
        move_ee(
            executor,
            place_approach,
            sim,
            viewer,
        )

        # 11. Lower onto the support.
        move_ee(
            executor,
            place_xyz,
            sim,
            viewer,
        )

        # 12. Release object.
        release_result = gripper.open(
            viewer=viewer,
            realtime=realtime,
        )

        if release_result.aborted:
            raise RuntimeError(release_result.reason)

        step_physics(
            model,
            data,
            sim.pick_and_place.release_settle_steps,
            viewer,
            realtime,
        )

        # 13. Verify physical stacking.
        final_pose = objects.get_pose(object_name)

        xy_error = float(
            np.linalg.norm(
                final_pose.position_m[:2]
                - np.array([STACK_X, STACK_Y])
            )
        )

        expected_z = (
            support_top_z + spec.half_height_m
        )

        z_error = abs(
            float(final_pose.position_m[2]) - expected_z
        )

        support_contact = check_support_contact(
            model,
            data,
            spec.geom_name,
            support_geom,
        )

        finger_contacts = objects.get_contacts(object_name)

        carried = (
            finger_contacts.left_finger_contact
            or finger_contacts.right_finger_contact
        )

        settled = (
            final_pose.speed_m_s
            <= sim.pick_and_place.settled_speed_tolerance_m_s
        )

        placement_ok = (
            support_contact
            and not carried
            and settled
            and xy_error <= sim.pick_and_place.placement_xy_tolerance_m
            and z_error <= sim.pick_and_place.placement_z_tolerance_m
        )

        logger.info(
            "Placement result: %s",
            object_name,
        )

        logger.info(
            "XY error=%.4fm | Z error=%.4fm | "
            "Support contact=%s | Speed=%.4fm/s",
            xy_error,
            z_error,
            support_contact,
            final_pose.speed_m_s,
        )

        if not placement_ok:
            raise RuntimeError(
                f"Stack placement verification failed for {object_name}"
            )

        logger.info(
            "Successfully stacked: %s",
            object_name,
        )

        completed.append(object_name)

        # 14. Update support for the next object.
        support_geom = spec.geom_name

        support_top_z = (
            float(final_pose.position_m[2])
            + spec.half_height_m
        )
        support_xy = final_pose.position_m[:2].copy()

        # 15. Retreat before observing the next object.
        move_ee(
            executor,
            place_approach,
            sim,
            viewer,
        )

    logger.info("======================================")
    logger.info("STACKING COMPLETE")
    logger.info("Objects stacked: %s", completed)

    return completed


def main():

    sim = load_simulation_config()

    # Create exactly one model/data pair for both the viewer and robot.
    model, data = load_model(sim.model.path)

    logger.info("Launching MuJoCo stacking simulation")

    with mujoco.viewer.launch_passive(model, data) as viewer:

        completed = run_stacking(
            model=model,
            data=data,
            viewer=viewer,
        )

        logger.info(
            "Final stacking result: %s",
            completed,
        )

        logger.info("Close the viewer to exit.")

        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()

            if sim.simulation.realtime_sync:
                time.sleep(float(model.opt.timestep))


if __name__ == "__main__":
    main()
