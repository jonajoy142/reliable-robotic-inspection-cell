"""Controlled failure-scenario demonstration for Milestone 5 verification."""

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
    FaultConfig,
    FaultType,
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

ALL_FAULTS: tuple[FaultType, ...] = (
    FaultType.MISSED_GRASP,
    FaultType.INSUFFICIENT_CLOSURE,
    FaultType.LOW_FRICTION_SLIP,
    FaultType.TRANSPORT_DROP,
    FaultType.WRONG_DESTINATION,
)


def run_fault_scenario(
    fault_type: FaultType,
    object_name: str = "part_block",
    headless: bool = True,
) -> PickPlaceResult:
    """Execute one reproducible fault injection scenario."""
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
    fault = FaultConfig(fault_type=fault_type)

    if headless:
        return executor.execute(
            object_name=object_name, fault=fault, viewer=None, realtime=False
        )

    result: PickPlaceResult | None = None
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            result = executor.execute(
                object_name=object_name,
                fault=fault,
                viewer=viewer,
                realtime=cfg.simulation.realtime_sync,
            )
            logger.info("Fault scenario finished. Close viewer window to exit.")
            while viewer.is_running():
                mujoco.mj_step(model, data)
                viewer.sync()
                if cfg.simulation.realtime_sync:
                    time.sleep(float(model.opt.timestep))
    except KeyboardInterrupt:
        logger.info("Fault demo interrupted by user; exiting cleanly.")
    if result is None:
        raise RuntimeError("Viewer closed before fault execution completed")
    return result


def main() -> None:
    """Run all five Milestone 5 fault scenarios or a selected scenario."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    parser = argparse.ArgumentParser(description="Demonstrate physical manipulation faults.")
    parser.add_argument(
        "--fault",
        choices=[f.value for f in ALL_FAULTS],
        default=None,
        help="Run a single fault scenario (defaults to running all 5 headless).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening the MuJoCo graphical viewer.",
    )
    args = parser.parse_args()

    selected = (FaultType(args.fault),) if args.fault else ALL_FAULTS
    all_detected = True
    for ft in selected:
        use_headless = True if (args.headless or len(selected) > 1) else False
        res = run_fault_scenario(ft, headless=use_headless)
        detected = not res.success
        all_detected = all_detected and detected
        print(
            f"[{ft.value:20s}] detected_failure={detected} | "
            f"stage={res.failure_stage} | reason={res.reason}"
        )

    sys.exit(0 if all_detected else 1)


if __name__ == "__main__":
    main()
