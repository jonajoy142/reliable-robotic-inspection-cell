"""Interactive MuJoCo simulation runner for the inspection cell."""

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
    ForwardKinematics,
    RobotController,
    load_model,
    load_simulation_config,
)

logger = logging.getLogger(__name__)


def main() -> None:
    """Load the inspection cell model and run the interactive MuJoCo viewer."""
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
    controller.set_configuration_deg(cfg.simulation.initial_angles_deg)

    logger.info(
        "MuJoCo model loaded: bodies=%d, joints=%d, actuators=%d",
        model.nbody,
        model.njnt,
        model.nu,
    )
    logger.info(
        "Initial pose (deg): %s | tool_tip (m): %s",
        cfg.simulation.initial_angles_deg,
        controller.get_end_effector_position().round(4).tolist(),
    )

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running():
                mujoco.mj_step(model, data)
                viewer.sync()
                if cfg.simulation.realtime_sync:
                    time.sleep(model.opt.timestep)
    except KeyboardInterrupt:
        logger.info("Simulation interrupted by user; shutting down cleanly.")


if __name__ == "__main__":
    main()
