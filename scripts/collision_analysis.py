"""Collision-aware configuration analysis across multiple base yaw angles."""

from __future__ import annotations

import logging
import math
from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import (  # noqa: E402
    CollisionChecker,
    ForwardKinematics,
    load_model,
    load_simulation_config,
)


def main() -> None:
    """Evaluate robot-table and self-collisions across representative yaw/shoulder/elbow poses."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
    )
    cfg = load_simulation_config()
    model, _ = load_model(cfg.model.path)
    fk = ForwardKinematics(
        model,
        site_name=cfg.model.end_effector_site,
        joint_names=cfg.model.joints,
    )
    checker = CollisionChecker.from_config(model, cfg.collision, kinematics=fk)

    print("3-DOF Collision-aware configuration check")
    print("-" * 92)
    for yaw_deg in (-45.0, 0.0, 45.0):
        for shoulder_deg in (-30.0, 0.0, 30.0):
            for elbow_deg in (0.0, 60.0, 90.0):
                q_rad = [
                    math.radians(yaw_deg),
                    math.radians(shoulder_deg),
                    math.radians(elbow_deg),
                ]
                pos = fk.evaluate(q_rad)
                report = checker.check_configuration(q_rad)
                in_box = cfg.workspace.task_bounds.contains(pos)
                status = "VALID" if (in_box and report.is_collision_free) else "INVALID"
                safety = "SAFE" if report.is_collision_free else "COLLISION"
                print(
                    f"Yaw={yaw_deg:>5.1f}° Shoulder={shoulder_deg:>5.1f}° Elbow={elbow_deg:>5.1f}° | "
                    f"XYZ=({pos[0]: .3f}, {pos[1]: .3f}, {pos[2]: .3f}) | "
                    f"{safety:<9} | {status}"
                )
                if not report.is_collision_free:
                    print(f"    {report.summary}")

    if checker.excluded_pairs:
        print("-" * 92)
        print("Documented collision-pair exclusions:")
        for item in checker.excluded_pairs:
            print(f"  - {item}")


if __name__ == "__main__":
    main()
