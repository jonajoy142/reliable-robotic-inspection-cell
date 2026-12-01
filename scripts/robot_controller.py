"""Joint-space controller demonstration script for 3-DOF smooth waypoint tracking."""

from __future__ import annotations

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
    RobotController,
    load_model,
    load_simulation_config,
)

logger = logging.getLogger(__name__)

WAYPOINTS_DEG: tuple[tuple[float, float, float], ...] = (
    (0.0, -30.0, 30.0),
    (30.0, -15.0, 30.0),
    (-30.0, -15.0, 30.0),
    (0.0, -30.0, 30.0),
)


def main() -> None:
    """Execute 3-joint waypoints and keep the viewer open until closed by user."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
    )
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
    checker = CollisionChecker.from_config(model, cfg.collision, kinematics=fk)
    controller.set_configuration_deg(WAYPOINTS_DEG[0])

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            for target_deg in WAYPOINTS_DEG[1:]:
                if not viewer.is_running():
                    break
                logger.info("Moving to target angles (deg): %s", target_deg)
                result = controller.move_to_deg(
                    target_deg,
                    viewer=viewer,
                    realtime=cfg.simulation.realtime_sync,
                    collision_checker=checker,
                    abort_on_collision=True,
                )
                ee_pos = controller.get_end_effector_position()
                logger.info(
                    "Status=%s | Actual deg=%s | Max error=%.4f rad | tool_tip=%s",
                    "OK" if result.success else f"FAILED ({result.reason})",
                    controller.get_actual_joint_positions_deg().round(2).tolist(),
                    result.max_error_rad,
                    ee_pos.round(4).tolist(),
                )

            logger.info("Waypoints complete. Close the MuJoCo viewer window to exit.")
            while viewer.is_running():
                mujoco.mj_step(model, data)
                viewer.sync()
                if cfg.simulation.realtime_sync:
                    time.sleep(float(model.opt.timestep))
    except KeyboardInterrupt:
        logger.info("Controller interrupted by user; shutting down cleanly.")


if __name__ == "__main__":
    main()
