"""Forward kinematics verification script for the 3-DOF manipulator."""

from __future__ import annotations

import logging
import math
from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import (  # noqa: E402
    ForwardKinematics,
    load_model,
    load_simulation_config,
)


def main() -> None:
    """Evaluate 3-DOF forward kinematics at zero, positive, and negative base yaw."""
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
    base_xy = fk.get_joint_world_anchor(0)[:2]

    configurations_deg = (
        (0.0, 0.0, 0.0),
        (0.0, -15.0, 30.0),
        (30.0, -15.0, 30.0),
        (-30.0, -15.0, 30.0),
        (45.0, -30.0, 45.0),
    )

    print("3-DOF Forward kinematics evaluation (world frame XYZ in metres)")
    print("-" * 98)
    for yaw_deg, shoulder_deg, elbow_deg in configurations_deg:
        q_rad = [
            math.radians(yaw_deg),
            math.radians(shoulder_deg),
            math.radians(elbow_deg),
        ]
        pos = fk.evaluate(q_rad, data=data)
        radial = math.hypot(pos[0] - base_xy[0], pos[1] - base_xy[1])
        print(
            f"Yaw={yaw_deg:>5.1f}° Shoulder={shoulder_deg:>5.1f}° Elbow={elbow_deg:>5.1f}° | "
            f"tool_tip: X={pos[0]: .4f}, Y={pos[1]: .4f}, Z={pos[2]: .4f} m | "
            f"Radial={radial:.4f} m"
        )


if __name__ == "__main__":
    main()
