"""M13 Step 4: Evaluate 3-DOF vs. 6-DOF workspace, pose reachability, singularities, and collisions."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

_ROOT_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _ROOT_DIR / "src"
for _p in (_SRC_DIR, _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from manipulation import (  # noqa: E402
    CollisionChecker,
    CollisionConfig,
    ForwardKinematics,
    InverseKinematicsSolver,
    PoseInverseKinematicsSolver,
    desired_vertical_gripper_rotation,
    load_model,
)
from manipulation.config import load_yaml_mapping  # noqa: E402
from manipulation.kinematics import rotation_error_vector  # noqa: E402
from tools.wilson_ci import wilson_ci  # noqa: E402


def evaluate_arm_workspace(cfg: dict[str, Any], arm_key: str) -> dict[str, Any]:
    """Evaluate Cartesian + orientation reachability, singularities, and collisions."""
    arm_cfg = cfg[arm_key]
    model_path = _ROOT_DIR / arm_cfg["model"]["path"]
    model, _ = load_model(model_path)
    joints = tuple(arm_cfg["model"]["joints"])
    fk = ForwardKinematics(model, arm_cfg["model"]["end_effector_site"], joints)

    col_cfg = CollisionConfig(
        contact_distance_threshold_m=float(cfg["collision"]["contact_distance_threshold_m"]),
        robot_geoms=frozenset(cfg["collision"]["robot_geoms"]),
        table_geoms=frozenset(cfg["collision"]["table_geoms"]),
        excluded_pairs=(),
    )
    cc = CollisionChecker.from_config(model, col_cfg, fk)
    is_6dof = fk.num_joints >= 6

    ik_pos = InverseKinematicsSolver(
        fk,
        damping=float(cfg["ik"]["damping"]),
        tolerance_m=0.001,
        max_iterations=int(cfg["ik"]["max_iterations"]),
        max_step_rad=float(cfg["ik"]["max_step_rad"]),
    )
    ik_pose = (
        PoseInverseKinematicsSolver(
            fk,
            damping=float(cfg["ik"]["damping"]),
            position_tolerance_m=0.001,
            orientation_tolerance_deg=1.0,
            max_iterations=int(cfg["ik"]["max_iterations"]),
            max_step_rad=float(cfg["ik"]["max_step_rad"]),
        )
        if is_6dof
        else None
    )

    xs = np.linspace(0.34, 0.62, 5)
    ys = np.linspace(-0.22, 0.26, 7)
    yaws_deg = (-135.0, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0)
    z_target = 0.374

    pos_only_ok = 0
    full_pose_ok = 0
    col_free_pose_ok = 0
    total_poses = 0
    pitch_tilts_deg: list[float] = []
    min_singular_vals: list[float] = []

    for x in xs:
        for y in ys:
            for yaw_deg in yaws_deg:
                total_poses += 1
                t_xyz = np.array([float(x), float(y), z_target], dtype=float)
                t_rot = desired_vertical_gripper_rotation(math.radians(yaw_deg))
                if is_6dof and ik_pose is not None:
                    res = ik_pose.solve(t_xyz, t_rot)
                    pos_ok = res.position_error_m <= 0.001
                    pose_ok = res.converged
                    q_sol = res.joint_angles_rad
                    ach_rot = res.achieved_rotation
                    min_sv = res.min_singular_value
                else:
                    r3 = ik_pos.solve(t_xyz)
                    pos_ok = r3.converged
                    q_sol = r3.joint_angles_rad
                    _, ach_rot = fk.evaluate_pose(q_sol)
                    jac6 = fk.compute_pose_jacobian(fk._scratch_data)
                    svals = np.linalg.svd(jac6, compute_uv=False)
                    min_sv = float(np.min(svals)) if svals.size else 0.0
                    # Check if achieved pose also satisfies 1.0 deg orientation criterion.
                    ori_err = math.degrees(float(np.linalg.norm(rotation_error_vector(t_rot, ach_rot))))
                    pose_ok = pos_ok and ori_err <= 1.0

                # Measure tool verticality (tilt away from -Z world).
                tool_x = ach_rot[:, 0]
                tilt_deg = math.degrees(math.acos(float(np.clip(np.dot(tool_x, [0.0, 0.0, -1.0]), -1.0, 1.0))))
                if pos_ok:
                    pos_only_ok += 1
                    pitch_tilts_deg.append(tilt_deg)
                    min_singular_vals.append(min_sv)
                if pose_ok:
                    full_pose_ok += 1
                    rep = cc.check_configuration(q_sol, finger_width_m=0.056)
                    if rep.is_collision_free:
                        col_free_pose_ok += 1

    # Explicitly evaluate wrist singularity sensitivity for 6-DOF (wrist_pitch_joint = 0 rad).
    singularity_check = None
    if is_6dof:
        q_sing = np.radians([0.0, -25.0, 60.0, 0.0, 0.0, 0.0])
        fk.evaluate_pose(q_sing, fk._scratch_data)
        j_sing = fk.compute_pose_jacobian(fk._scratch_data)
        sv_sing = float(np.min(np.linalg.svd(j_sing, compute_uv=False)))
        singularity_check = {
            "collinear_wrist_pitch_zero_sv_min": round(sv_sing, 6),
            "singular_rank_drop": sv_sing < 1e-3,
        }

    _, ci_lo, ci_hi = wilson_ci(col_free_pose_ok, total_poses)
    return {
        "arm": arm_key,
        "dof": fk.num_joints,
        "total_pose_queries": total_poses,
        "position_reachable_count": pos_only_ok,
        "position_reachable_pct": round(100.0 * pos_only_ok / total_poses, 3),
        "full_6d_pose_reachable_count": full_pose_ok,
        "full_6d_pose_reachable_pct": round(100.0 * full_pose_ok / total_poses, 3),
        "collision_free_pose_count": col_free_pose_ok,
        "collision_free_pose_pct": round(100.0 * col_free_pose_ok / total_poses, 3),
        "collision_free_wilson_95_ci_pct": [round(ci_lo, 3), round(ci_hi, 3)],
        "mean_tool_vertical_tilt_deg": round(float(np.mean(pitch_tilts_deg)), 3) if pitch_tilts_deg else None,
        "max_tool_vertical_tilt_deg": round(float(np.max(pitch_tilts_deg)), 3) if pitch_tilts_deg else None,
        "min_observed_singular_value": round(float(np.min(min_singular_vals)), 5) if min_singular_vals else 0.0,
        "median_singular_value": round(float(np.median(min_singular_vals)), 5) if min_singular_vals else 0.0,
        "wrist_singularity_probe": singularity_check,
    }


def main() -> None:
    cfg = load_yaml_mapping(_ROOT_DIR / "config" / "fixture_m13.yaml")
    out = {
        "arm_3dof": evaluate_arm_workspace(cfg, "arm_3dof"),
        "arm_6dof": evaluate_arm_workspace(cfg, "arm_6dof"),
    }
    target = _ROOT_DIR / "benchmarks" / "m13_workspace_comparison.json"
    target.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"Saved: {target}")


if __name__ == "__main__":
    main()
