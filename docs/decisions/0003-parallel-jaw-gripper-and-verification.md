# ADR 0003: Parallel-Jaw Gripper Mechanism and Independent Physical Verification

- **Status:** Accepted
- **Date:** 2026-12-01
- **Decision owners:** Project maintainer

## Context

Milestone 5 introduces physical object manipulation on the 3-DOF arm. A realistic pick-and-place baseline must hold objects through MuJoCo contact and friction forces rather than mocap welding or teleportation, and must separate gripper command completion from independent physical verification.

## Decision

1. **Tendon + Equality Coupled Parallel-Jaw Gripper:** Mount `gripper_base` at `pos="0.30 0 0"` on `forearm` with `tool_tip` at `pos="0.10 0 0"` (`0.40 m` from the elbow, preserving Milestone 4 arm kinematics). Drive `left_finger_joint` (`+Y`) and `right_finger_joint` (`-Y`) symmetrically using `gripper_tendon` (`q_left + q_right = opening_width`), an `<equality><joint>` centring constraint (`polycoef="0 1 0 0 0"`), and `<position name="gripper_motor" kp="600" forcerange="-40 40"/>`.
2. **Contact Mechanics:** Separate visual finger housings (`contype="0" conaffinity="0"`) from `condim="4"` collision pads (`friction="1.2 0.01 0.001"`) so opposing normal forces and Coulomb/torsional friction support dynamic `freejoint` objects (`part_block`, `part_cylinder`, `part_small_block`).
3. **Independent Verification (`src/manipulation/verification.py`):** Isolate `GraspVerifier` and `PlacementVerifier` from `GripperController` command status, relying strictly on physical height gain, opposing finger contact forces, support-surface separation, `tool_tip` proximity, settled speed, and destination tolerances.

## Consequences

- Payload gravity torque during lifting is physically reflected at `shoulder_motor` and `elbow_motor` (arm `gravcomp="1"` compensates arm links only), requiring higher joint stiffness (`kp=200`, `kp=140`) to track within `0.005 rad`.
- Faults such as `LOW_FRICTION_SLIP` and `TRANSPORT_DROP` emerge naturally from physics without scripted outcome overrides.
