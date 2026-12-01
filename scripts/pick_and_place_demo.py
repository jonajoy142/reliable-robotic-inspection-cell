"""Full Milestone 5 physical pick-and-place demonstration script."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
import time

import mujoco
import mujoco.viewer

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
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

logger = logging.getLogger(__name__)


def run_pick_and_place(
    object_name: str | None = None,
    destination_xy: tuple[float, float] | None = None,
    headless: bool = False,
) -> PickPlaceResult:
    """Execute physical pick-and-place with independent grasp and placement checks."""
    cfg = load_simulation_config()
    model, data = load_model(cfg.model.path)
    fk = ForwardKinematics(model, cfg.model.end_effector_site, cfg.model.joints)
    ik = InverseKinematicsSolver.from_config(fk, cfg.ik)
    arm = RobotController(model, data, fk, cfg.model.actuators, cfg.controller)
    gripper = GripperController(model, data, cfg.gripper)
    checker = CollisionChecker.from_config(model, cfg.collision, fk)
    objects = ObjectManager(
        model,
        data,
        cfg.objects,
        finger_pad_geoms=cfg.gripper.finger_pad_geoms,
        support_geom=cfg.pick_and_place.support_geom,
    )

    arm.set_configuration_deg(cfg.simulation.initial_angles_deg)
    gripper.set_configuration_width_m(cfg.gripper.open_width_m)

    executor = PickAndPlaceExecutor(
        model=model,
        data=data,
        fk=fk,
        ik_solver=ik,
        arm_controller=arm,
        gripper=gripper,
        collision_checker=checker,
        objects=objects,
        config=cfg.pick_and_place,
    )

    if headless:
        result = executor.execute(
            object_name=object_name,
            destination_xy=destination_xy,
            viewer=None,
            realtime=False,
        )
        _log_summary(result)
        return result

    result: PickPlaceResult | None = None
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            result = executor.execute(
                object_name=object_name,
                destination_xy=destination_xy,
                viewer=viewer,
                realtime=cfg.simulation.realtime_sync,
            )
            _log_summary(result)
            logger.info("Pick-and-place demo complete. Close viewer window to exit.")
            while viewer.is_running():
                mujoco.mj_step(model, data)
                viewer.sync()
                if cfg.simulation.realtime_sync:
                    time.sleep(float(model.opt.timestep))
    except KeyboardInterrupt:
        logger.info("Demonstration interrupted by user; exiting cleanly.")

    if result is None:
        raise RuntimeError("Pick-and-place viewer closed before execution completed")
    return result


def _log_summary(result: PickPlaceResult) -> None:
    logger.info(
        "Object=%s | Success=%s | Init=%s -> Final=%s | Dest=%s",
        result.object_name,
        result.success,
        result.initial_object_xyz.round(4).tolist(),
        result.final_object_xyz.round(4).tolist(),
        list(result.destination_xy),
    )
    if result.grasp_verification is not None:
        logger.info("  Grasp verification:     %s", result.grasp_verification.state.value)
    if result.transport_verification is not None:
        logger.info("  Transport verification: %s", result.transport_verification.state.value)
    if result.placement_verification is not None:
        logger.info("  Placement verification: %s", result.placement_verification.outcome.value)
    logger.info("  Summary: %s", result.reason)


def main() -> None:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    parser = argparse.ArgumentParser(description="Run physical pick-and-place demonstration.")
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
        "--headless",
        action="store_true",
        help="Run physics without opening the graphical MuJoCo viewer.",
    )
    args = parser.parse_args()

    dest = (args.dest[0], args.dest[1]) if args.dest is not None else None
    result = run_pick_and_place(
        object_name=args.object,
        destination_xy=dest,
        headless=args.headless,
    )
    sys.exit(0 if result.success else 1)


if __name__ == "__main__":
    main()
