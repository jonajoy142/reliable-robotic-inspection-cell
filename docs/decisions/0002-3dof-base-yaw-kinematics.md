# ADR 0002: Extending the Inspection Arm to 3-DOF Spatial Positioning

- **Status:** Accepted
- **Date:** 2026-12-01
- **Decision owners:** Project maintainer

## Context

Milestones 1–3 validated MuJoCo physics, kinematics, collision checking, and workspace analysis using a 2-DOF planar arm (`shoulder_joint` and `elbow_joint` around `+Y`). Because both joints operated solely in the `X-Z` plane (`Y = 0.0` m), the manipulator could not reach off-axis inspection targets across the table width (`Y in [-0.40, 0.40]` m).

## Decision

Introduce a vertical-axis `base_yaw_joint` (`axis="0 0 1"`) inside a new `yaw_turret` body mounted atop `robot_base` (`pos="0 0 0.18"`), placing `upper_arm` at `pos="0 0 0.18"` on `yaw_turret` so the shoulder pivot stays at world `(-0.10, 0, 0.54)` m while rotating the entire arm assembly in 3D space.

- **Joint ordering:** `("base_yaw_joint", "shoulder_joint", "elbow_joint")`, matching the XML kinematic tree and `config/simulation.yaml`.
- **Visual vs. collision separation:** `base_column` rotates visually with `yaw_turret` while retaining `contype="0" conaffinity="0"` so it does not create false static-parent pivot collisions with `upper_arm_link`.
- **Scope boundary:** Three DOF enable 3D XYZ end-effector positioning (`tool_tip`), not arbitrary 3D orientation control; wrist joints and a parallel gripper remain deferred to Milestone 5.

## Consequences

- `InverseKinematicsSolver` drops the 2-DOF `|Y| <= plane_y_tolerance_m` rejection and uses yaw-aligned fallback seeds (`atan2(dy, dx)`) when escaping singular starting postures.
- `WorkspaceAnalyzer` samples a 3D joint grid (`base_yaw`, `shoulder`, `elbow`) and records 3D coordinates `(X, Y, Z)`.
- `demonstrate_ik.py` and `robot_controller.py` keep the interactive `mjpython` passive viewer open (`while viewer.is_running():`) until closed by the user rather than exiting after a fixed timeout.
