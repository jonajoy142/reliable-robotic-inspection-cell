"""End-to-end 3-DOF IK, validation, collision check, and motion demonstration."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
import time
from typing import Sequence

import mujoco
import mujoco.viewer
import numpy as np

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import (  # noqa: E402
    CollisionChecker,
    ForwardKinematics,
    InverseKinematicsSolver,
    RobotController,
    load_model,
    load_simulation_config,
)

logger = logging.getLogger(__name__)

DEFAULT_NONZERO_Y_TARGET = (0.550, 0.300, 0.550)
DEFAULT_ZERO_Y_REGRESSION_TARGET = (0.721, 0.000, 0.553)
DEFAULT_UNSAFE_OR_UNREACHABLE_TARGETS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("Unreachable out-of-reach target", (1.200, 0.000, 0.600)),
    ("Table-colliding target (non-zero Y)", (0.600, 0.200, 0.300)),
)


def attempt_target_reach(
    target_xyz: Sequence[float],
    controller: RobotController,
    fk: ForwardKinematics,
    ik_solver: InverseKinematicsSolver,
    collision_checker: CollisionChecker,
    viewer: mujoco.viewer.Handle | None = None,
    realtime: bool = False,
) -> bool:
    """Solve 3D IK, validate limits and collisions, and execute if safe."""
    target = np.asarray(target_xyz, dtype=float)
    logger.info("Requested target XYZ (m): %s", target.round(4).tolist())

    initial_q = controller.get_actual_joint_positions_rad()
    ik_result = ik_solver.solve(target, initial_angles_rad=initial_q)
    if not ik_result.converged:
        logger.warning("Target rejected by IK: %s", ik_result.reason)
        return False

    limits_ok, limit_reason = controller.validate_joint_limits_rad(
        ik_result.joint_angles_rad
    )
    if not limits_ok:
        logger.warning("Target rejected by joint-limit check: %s", limit_reason)
        return False

    goal_collision = collision_checker.check_configuration(ik_result.joint_angles_rad)
    if not goal_collision.is_collision_free:
        logger.warning("Target rejected by collision check: %s", goal_collision.summary)
        return False

    logger.info(
        "IK converged in %d iterations -> joints (deg)=%s (IK err=%.5f m); collision-free.",
        ik_result.iterations,
        ik_result.joint_angles_deg.round(2).tolist(),
        ik_result.position_error_m,
    )

    move_result = controller.move_to_rad(
        ik_result.joint_angles_rad,
        viewer=viewer,
        realtime=realtime,
        collision_checker=collision_checker,
        abort_on_collision=True,
    )
    actual_xyz = controller.get_end_effector_position()
    cartesian_error_m = float(np.linalg.norm(target - actual_xyz))

    logger.info(
        "Target XYZ: %s m | Actual XYZ: %s m | Cartesian Error: %.5f m | Motion: %s",
        target.round(4).tolist(),
        actual_xyz.round(4).tolist(),
        cartesian_error_m,
        "SUCCESS" if move_result.success else f"FAILED ({move_result.reason})",
    )
    return move_result.success


def _run_sequence(
    targets: Sequence[tuple[str, Sequence[float]]],
    controller: RobotController,
    fk: ForwardKinematics,
    ik_solver: InverseKinematicsSolver,
    checker: CollisionChecker,
    viewer: mujoco.viewer.Handle | None,
    realtime: bool,
) -> bool:
    """Reject unsafe targets and execute all validated targets in sequence."""
    for label, bad_target in DEFAULT_UNSAFE_OR_UNREACHABLE_TARGETS:
        if viewer is not None and not viewer.is_running():
            return False
        logger.info("--- Testing rejection: %s ---", label)
        if attempt_target_reach(
            bad_target,
            controller,
            fk,
            ik_solver,
            checker,
            viewer=viewer,
            realtime=realtime,
        ):
            logger.error("Expected %s to be rejected!", label)
            return False

    for label, good_target in targets:
        if viewer is not None and not viewer.is_running():
            return False
        logger.info("--- Moving to validated target: %s ---", label)
        if not attempt_target_reach(
            good_target,
            controller,
            fk,
            ik_solver,
            checker,
            viewer=viewer,
            realtime=realtime,
        ):
            return False
    return True


def run_demonstration(
    target_xyz: Sequence[float] = DEFAULT_NONZERO_Y_TARGET,
    regression_target_xyz: Sequence[float] | None = DEFAULT_ZERO_Y_REGRESSION_TARGET,
    headless: bool = False,
) -> bool:
    """Run the Milestone 4 3-DOF IK reaching demonstration.

    In interactive mode (``headless=False``), the MuJoCo passive viewer stays
    open until the user closes the window or presses Ctrl+C.
    """
    cfg = load_simulation_config()
    model, data = load_model(cfg.model.path)
    fk = ForwardKinematics(
        model,
        site_name=cfg.model.end_effector_site,
        joint_names=cfg.model.joints,
    )
    controller = RobotController(
        model,
        data,
        kinematics=fk,
        actuator_names=cfg.model.actuators,
        config=cfg.controller,
    )
    ik_solver = InverseKinematicsSolver.from_config(fk, cfg.ik)
    checker = CollisionChecker.from_config(model, cfg.collision, kinematics=fk)

    controller.set_configuration_deg(cfg.simulation.initial_angles_deg)
    logger.info(
        "Starting configuration (deg): %s | initial tool_tip (m): %s",
        controller.get_actual_joint_positions_deg().round(2).tolist(),
        controller.get_end_effector_position().round(4).tolist(),
    )

    targets: list[tuple[str, Sequence[float]]] = [("Primary 3D target", target_xyz)]
    if regression_target_xyz is not None:
        targets.append(("Zero-Y regression target", regression_target_xyz))

    if headless:
        return _run_sequence(
            targets,
            controller,
            fk,
            ik_solver,
            checker,
            viewer=None,
            realtime=False,
        )

    sequence_ok = False
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            sequence_ok = _run_sequence(
                targets,
                controller,
                fk,
                ik_solver,
                checker,
                viewer=viewer,
                realtime=cfg.simulation.realtime_sync,
            )
            logger.info("Demonstration finished (success=%s). Close viewer window to exit.", sequence_ok)
            while viewer.is_running():
                mujoco.mj_step(model, data)
                viewer.sync()
                if cfg.simulation.realtime_sync:
                    time.sleep(float(model.opt.timestep))
    except KeyboardInterrupt:
        logger.info("Demonstration interrupted by user; exiting cleanly.")
    return sequence_ok


def main() -> None:
    """CLI entrypoint for the 3-DOF IK demonstration."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Demonstrate 3-DOF IK, collision checking, and controlled motion."
    )
    parser.add_argument(
        "--target",
        nargs=3,
        type=float,
        default=list(DEFAULT_NONZERO_Y_TARGET),
        metavar=("X", "Y", "Z"),
        help="Primary 3D target XYZ position in metres.",
    )
    parser.add_argument(
        "--skip-regression",
        action="store_true",
        help="Skip the zero-Y regression move after the primary target.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run physics without opening the graphical MuJoCo viewer.",
    )
    args = parser.parse_args()

    success = run_demonstration(
        target_xyz=tuple(args.target),
        regression_target_xyz=None if args.skip_regression else DEFAULT_ZERO_Y_REGRESSION_TARGET,
        headless=args.headless,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
