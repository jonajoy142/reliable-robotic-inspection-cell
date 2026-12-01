"""Parallel-jaw gripper opening/closing demonstration script."""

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
    ForwardKinematics,
    GripperController,
    GripperLimitError,
    RobotController,
    load_model,
    load_simulation_config,
)

logger = logging.getLogger(__name__)


def run_gripper_demo(headless: bool = False) -> bool:
    """Cycle the gripper symmetrically across target widths and validate limits."""
    cfg = load_simulation_config()
    model, data = load_model(cfg.model.path)
    fk = ForwardKinematics(model, cfg.model.end_effector_site, cfg.model.joints)
    arm = RobotController(model, data, fk, cfg.model.actuators, cfg.controller)
    gripper = GripperController(model, data, cfg.gripper)
    arm.set_configuration_deg(cfg.simulation.initial_angles_deg)

    # Verify limit rejection cleanly.
    try:
        gripper.set_target_width_m(0.150)
        return False
    except GripperLimitError as exc:
        logger.info("Out-of-range gripper command rejected as expected: %s", exc)

    widths = (0.080, 0.040, 0.000, 0.080)

    if headless:
        for w in widths:
            status = gripper.move_to_width_m(w, realtime=False)
            logger.info(
                "Target=%.3f m | Actual=%.4f m | L=%.4f m R=%.4f m | %s",
                status.target_width_m,
                status.actual_width_m,
                status.left_finger_m,
                status.right_finger_m,
                status.reason,
            )
            if not status.success:
                return False
        return True

    ok = True
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            for w in widths:
                if not viewer.is_running():
                    return False
                status = gripper.move_to_width_m(
                    w, viewer=viewer, realtime=cfg.simulation.realtime_sync
                )
                logger.info(
                    "Target=%.3f m | Actual=%.4f m | L=%.4f m R=%.4f m",
                    status.target_width_m,
                    status.actual_width_m,
                    status.left_finger_m,
                    status.right_finger_m,
                )
                ok = ok and status.success

            logger.info("Gripper demonstration finished. Close viewer window to exit.")
            while viewer.is_running():
                mujoco.mj_step(model, data)
                viewer.sync()
                if cfg.simulation.realtime_sync:
                    time.sleep(float(model.opt.timestep))
    except KeyboardInterrupt:
        logger.info("Gripper demo interrupted by user; exiting cleanly.")
    return ok


def main() -> None:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    parser = argparse.ArgumentParser(description="Demonstrate parallel-jaw gripper control.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    args = parser.parse_args()
    sys.exit(0 if run_gripper_demo(headless=args.headless) else 1)


if __name__ == "__main__":
    main()
