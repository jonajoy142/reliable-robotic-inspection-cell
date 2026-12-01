"""Damped Least Squares 3D inverse kinematics CLI and verification script."""

from __future__ import annotations

import argparse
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
    InverseKinematicsSolver,
    load_model,
    load_simulation_config,
)


def _report_target(
    solver: InverseKinematicsSolver,
    checker: CollisionChecker,
    label: str,
    target_xyz: tuple[float, float, float],
    initial_rad: list[float] | None = None,
) -> None:
    res = solver.solve(target_xyz, initial_angles_rad=initial_rad)
    col = checker.check_configuration(res.joint_angles_rad) if res.converged else None
    print(f"[{label}] Target=({target_xyz[0]:.3f}, {target_xyz[1]:.3f}, {target_xyz[2]:.3f}) m")
    print(
        f"  Converged={res.converged} | Iterations={res.iterations} | "
        f"Error={res.position_error_m:.5f} m"
    )
    print(
        f"  Joints (deg)=({res.joint_angles_deg[0]:.2f}°, "
        f"{res.joint_angles_deg[1]:.2f}°, {res.joint_angles_deg[2]:.2f}°) | "
        f"Achieved=({res.achieved_position[0]:.4f}, {res.achieved_position[1]:.4f}, "
        f"{res.achieved_position[2]:.4f}) m"
    )
    print(f"  Reason: {res.reason}")
    if col is not None:
        print(f"  Collision check: {col.summary}")


def main() -> None:
    """Solve 3D IK for a CLI target or representative 3-DOF test targets."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run 3-DOF DLS inverse kinematics.")
    parser.add_argument(
        "--target",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="Optional target XYZ position in metres.",
    )
    args = parser.parse_args()

    cfg = load_simulation_config()
    model, _ = load_model(cfg.model.path)
    fk = ForwardKinematics(
        model,
        site_name=cfg.model.end_effector_site,
        joint_names=cfg.model.joints,
    )
    solver = InverseKinematicsSolver.from_config(fk, cfg.ik)
    checker = CollisionChecker.from_config(model, cfg.collision, kinematics=fk)

    initial_rad = [math.radians(a) for a in cfg.simulation.initial_angles_deg]

    if args.target is not None:
        _report_target(solver, checker, "CLI Target", tuple(args.target), initial_rad)
        return

    _report_target(solver, checker, "Non-Zero +Y Target", (0.550, 0.300, 0.550), initial_rad)
    _report_target(solver, checker, "Non-Zero -Y Target", (0.550, -0.300, 0.550), initial_rad)
    _report_target(solver, checker, "Zero-Y Regression Target", (0.721, 0.000, 0.553), initial_rad)
    _report_target(solver, checker, "Out-of-Reach Target", (1.200, 0.000, 0.600), initial_rad)


if __name__ == "__main__":
    main()
