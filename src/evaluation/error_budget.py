"""Non-invasive M14 error-budget instrumentation for M13 precision fixture placement.

Instruments perception (bracket and reference marker), camera-to-robot / marker
frame-chain target estimation, IK residuals, joint-space controller tracking and
achieved Cartesian pose errors, grasp-closure and in-hand slip shifts, and
post-release settling/retreat disturbances without altering physics, control,
calibration parameters, or historical M13 outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import mujoco
import numpy as np

from application.fixture_task import FixtureTaskCell, FixtureTrialResult
from manipulation.controller import MoveResult
from perception.frames import InspectionFrameTree, TransformSE3

WAYPOINT_STAGES: tuple[str, ...] = (
    "PICK_APPROACH",
    "PICK_DESCEND",
    "PICK_LIFT",
    "PLACE_APPROACH",
    "PLACE_DESCEND",
    "PLACE_RETREAT",
)


def _wrap_deg(angle_deg: float) -> float:
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def _wrap_rad(angle_rad: float) -> float:
    return ((float(angle_rad) + math.pi) % (2.0 * math.pi)) - math.pi


def _rot2d(yaw_rad: float) -> np.ndarray:
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    return np.array([[c, -s], [s, c]], dtype=float)


def _tool_yaw_and_tilt_deg(rot: np.ndarray) -> tuple[float, float]:
    """Extract horizontal jaw yaw (rad) and vertical tip tilt (deg) from tool_tip ``3x3`` rot."""
    # desired_tilted_gripper_rotation defines tool_y = [-sin(yaw), cos(yaw), 0]
    # and tool_x = [..., ..., -cos(tilt)], so jaw yaw is exact across any wrist tilt.
    yaw_rad = math.atan2(float(-rot[0, 1]), float(rot[1, 1]))
    tilt_deg = math.degrees(math.acos(float(np.clip(-rot[2, 0], -1.0, 1.0))))
    return yaw_rad, tilt_deg


def _read_tool_world_pose(cell: FixtureTaskCell) -> tuple[np.ndarray, float, float]:
    """Read live MuJoCo ``tool_tip`` ``(xyz_m, yaw_rad, tilt_deg)`` after forward kinematics."""
    mujoco.mj_forward(cell.model, cell.data)
    pos = np.asarray(cell.data.site_xpos[cell.fk.site_id], dtype=float).copy()
    rot = np.asarray(cell.data.site_xmat[cell.fk.site_id], dtype=float).reshape(3, 3)
    yaw_rad, tilt_deg = _tool_yaw_and_tilt_deg(rot)
    return pos, yaw_rad, tilt_deg


def _read_bracket_contacts(cell: FixtureTaskCell) -> tuple[bool, bool, bool, bool]:
    """Return ``(left_finger, right_finger, support_table, fixture_rail)`` contact booleans."""
    bracket_gid = cell.verifier._bracket_geom_id  # noqa: SLF001
    support_gid = cell.verifier._support_geom_id  # noqa: SLF001
    left_gid = mujoco.mj_name2id(
        cell.model, mujoco.mjtObj.mjOBJ_GEOM, cell.gripper.config.finger_pad_geoms[0]
    )
    right_gid = mujoco.mj_name2id(
        cell.model, mujoco.mjtObj.mjOBJ_GEOM, cell.gripper.config.finger_pad_geoms[1]
    )
    rail_gids = {
        mujoco.mj_name2id(cell.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        for gname in ("fixture_rail_left", "fixture_rail_right", "fixture_rail_back")
    }
    rail_gids.discard(-1)

    has_left = False
    has_right = False
    has_support = False
    has_rail = False
    for idx in range(int(cell.data.ncon)):
        con = cell.data.contact[idx]
        g1, g2 = int(con.geom1), int(con.geom2)
        if bracket_gid not in (g1, g2):
            continue
        other = g2 if g1 == bracket_gid else g1
        if other == left_gid:
            has_left = True
        elif other == right_gid:
            has_right = True
        elif other == support_gid:
            has_support = True
        elif other in rail_gids:
            has_rail = True
    return has_left, has_right, has_support, has_rail


@dataclass(frozen=True)
class CalibrationChainError:
    """Measured perception and camera->marker->fixture frame-chain errors in true fixture frame."""

    extrinsic_tree_consistency_mm: float
    bracket_perc_dxy_fix_mm: tuple[float, float]
    bracket_perc_xy_mm: float
    bracket_perc_dz_mm: float
    bracket_perc_dyaw_deg: float
    bracket_datum_detected: bool
    bracket_pixel_count: int
    marker_found: bool
    marker_perc_dxy_fix_mm: tuple[float, float] | None
    marker_perc_xy_mm: float | None
    marker_perc_dz_mm: float | None
    marker_perc_dyaw_deg: float | None
    marker_pixel_count: int | None
    fixture_target_dxy_fix_mm: tuple[float, float]
    fixture_target_xy_mm: float
    fixture_target_dz_mm: float
    fixture_target_dyaw_deg: float


@dataclass(frozen=True)
class WaypointErrorRecord:
    """Commanded vs. IK vs. achieved controller/Cartesian telemetry for one waypoint."""

    stage: str
    cmd_xyz_m: tuple[float, float, float]
    cmd_yaw_deg: float
    ik_converged: bool
    ik_dxy_fix_mm: tuple[float, float] | None
    ik_xy_err_mm: float | None
    ik_dz_mm: float | None
    ik_dyaw_deg: float | None
    ik_tilt_deg: float | None
    ctrl_dxy_fix_mm: tuple[float, float] | None
    ctrl_xy_err_mm: float | None
    ctrl_dz_mm: float | None
    ctrl_dyaw_deg: float | None
    ctrl_tilt_deg: float | None
    achieved_tilt_deg: float | None
    total_dxy_fix_mm: tuple[float, float] | None
    total_xy_err_mm: float | None
    total_dz_mm: float | None
    total_dyaw_deg: float | None
    max_joint_err_rad: float | None
    joint_tracking_err_rad: tuple[float, ...] | None
    end_joint_vel_max_rad_s: float | None
    settled_within_tol: bool | None
    steps_executed: int
    aborted: bool


@dataclass(frozen=True)
class ContactStateSnapshot:
    """Bracket, tool_tip, gripper width, and contact flags at a physical execution checkpoint."""

    checkpoint: str
    bracket_xyz_m: tuple[float, float, float]
    bracket_yaw_rad: float
    bracket_tilt_deg: float
    bracket_speed_m_s: float
    tool_xyz_m: tuple[float, float, float]
    tool_yaw_rad: float
    tool_tilt_deg: float
    bracket_in_tool_local_xy_mm: tuple[float, float]
    bracket_minus_tool_yaw_deg: float
    bracket_in_fixture_xy_mm: tuple[float, float]
    bracket_in_fixture_z_err_mm: float
    bracket_in_fixture_yaw_deg: float
    gripper_opening_m: float
    left_finger_contact: bool
    right_finger_contact: bool
    support_contact: bool
    fixture_rail_contact: bool


@dataclass(frozen=True)
class TrialErrorBudget:
    """Complete decomposed error budget and exact 2D/yaw telescoping check for one trial."""

    arm_type: str
    condition: str
    seed: int
    executed: bool
    fixture_yaw_deg: float
    calibration_chain: CalibrationChainError | None
    waypoints: tuple[WaypointErrorRecord, ...]
    snapshots: dict[str, ContactStateSnapshot]
    # Decomposed signed contributions in true fixture XY (mm) and yaw (deg)
    comp_fixture_target_xy_mm: tuple[float, float] | None
    comp_fixture_target_yaw_deg: float | None
    comp_place_ik_xy_mm: tuple[float, float] | None
    comp_place_ik_yaw_deg: float | None
    comp_place_ctrl_xy_mm: tuple[float, float] | None
    comp_place_ctrl_yaw_deg: float | None
    comp_pick_and_grasp_in_hand_xy_mm: tuple[float, float] | None
    comp_pick_and_grasp_in_hand_yaw_deg: float | None
    comp_in_hand_slip_xy_mm: tuple[float, float] | None
    comp_in_hand_slip_yaw_deg: float | None
    comp_release_settle_shift_xy_mm: tuple[float, float] | None
    comp_release_settle_shift_yaw_deg: float | None
    comp_retreat_shift_xy_mm: tuple[float, float] | None
    comp_retreat_shift_yaw_deg: float | None
    # Sub-breakdowns of pick + grasp closure vs release/contact
    grasp_closure_world_xy_mm: float | None
    grasp_closure_yaw_shift_deg: float | None
    lift_slip_local_xy_mm: float | None
    lift_slip_yaw_deg: float | None
    transit_slip_local_xy_mm: float | None
    transit_slip_yaw_deg: float | None
    reconstructed_final_xy_mm: tuple[float, float] | None
    reconstructed_final_yaw_deg: float | None
    actual_final_xy_mm: tuple[float, float] | None
    actual_final_yaw_deg: float | None
    closure_residual_xy_mm: float | None
    closure_residual_yaw_deg: float | None


def _to_fixture_xy_mm(
    world_vec_xy_m: np.ndarray,
    fixture_yaw_rad: float,
) -> np.ndarray:
    """Rotate a 2D displacement vector from world frame into fixture XY (mm)."""
    return (_rot2d(-fixture_yaw_rad) @ np.asarray(world_vec_xy_m, dtype=float)) * 1000.0


def _capture_snapshot(
    cell: FixtureTaskCell,
    checkpoint: str,
    T_world_fixture_true: TransformSE3,
    bracket_half_height_m: float,
) -> ContactStateSnapshot:
    """Capture tool, bracket, gripper width, and contacts from live MuJoCo state."""
    mujoco.mj_forward(cell.model, cell.data)
    tree = InspectionFrameTree.from_mujoco(
        cell.model,
        cell.data,
        fixture_body=str(cell.fixture_cfg["body_name"]),
        marker_body=str(cell.fixture_cfg["marker_body_name"]),
        component_body=str(cell.bracket_cfg["body_name"]),
    )
    T_w_b = tree.T_world_component
    T_f_b = tree.T_fixture_component
    assert T_w_b is not None and T_f_b is not None

    b_xyz = T_w_b.translation_m
    b_yaw = T_w_b.yaw_rad
    b_tilt = math.degrees(
        math.acos(float(np.clip(np.dot(T_w_b.rotation[:, 2], np.array([0.0, 0.0, 1.0])), -1.0, 1.0)))
    )
    bid = cell.verifier._bracket_body_id  # noqa: SLF001
    b_speed = float(np.linalg.norm(cell.data.cvel[bid, 3:6]))

    tool_xyz, tool_yaw, tool_tilt = _read_tool_world_pose(cell)
    rel_world_xy = b_xyz[:2] - tool_xyz[:2]
    rel_local_xy_mm = (_rot2d(-tool_yaw) @ rel_world_xy) * 1000.0
    rel_yaw_deg = _wrap_deg(math.degrees(b_yaw - tool_yaw))

    f_xyz = T_f_b.translation_m
    left_c, right_c, sup_c, rail_c = _read_bracket_contacts(cell)
    return ContactStateSnapshot(
        checkpoint=checkpoint,
        bracket_xyz_m=(float(b_xyz[0]), float(b_xyz[1]), float(b_xyz[2])),
        bracket_yaw_rad=float(b_yaw),
        bracket_tilt_deg=float(b_tilt),
        bracket_speed_m_s=b_speed,
        tool_xyz_m=(float(tool_xyz[0]), float(tool_xyz[1]), float(tool_xyz[2])),
        tool_yaw_rad=float(tool_yaw),
        tool_tilt_deg=float(tool_tilt),
        bracket_in_tool_local_xy_mm=(float(rel_local_xy_mm[0]), float(rel_local_xy_mm[1])),
        bracket_minus_tool_yaw_deg=float(rel_yaw_deg),
        bracket_in_fixture_xy_mm=(float(f_xyz[0] * 1000.0), float(f_xyz[1] * 1000.0)),
        bracket_in_fixture_z_err_mm=float((f_xyz[2] - bracket_half_height_m) * 1000.0),
        bracket_in_fixture_yaw_deg=_wrap_deg(math.degrees(T_f_b.yaw_rad)),
        gripper_opening_m=float(cell.gripper.get_opening_width_m()),
        left_finger_contact=left_c,
        right_finger_contact=right_c,
        support_contact=sup_c,
        fixture_rail_contact=rail_c,
    )


def decompose_trial_error_budget(
    res: FixtureTrialResult,
    cal_err: CalibrationChainError | None,
    waypoints: Sequence[WaypointErrorRecord],
    snapshots: dict[str, ContactStateSnapshot],
    fixture_yaw_deg: float,
) -> TrialErrorBudget:
    """Compute signed fixture-frame error contributions and check telescoping closure."""
    wp_map = {w.stage: w for w in waypoints}
    place_wp = wp_map.get("PLACE_DESCEND")

    has_full_chain = (
        res.executed
        and res.placement is not None
        and cal_err is not None
        and place_wp is not None
        and place_wp.ik_dxy_fix_mm is not None
        and place_wp.ctrl_dxy_fix_mm is not None
        and all(
            k in snapshots
            for k in (
                "C1_pre_close",
                "C2_post_grasp_settle",
                "C3_post_lift",
                "C4_pre_release",
                "C5_post_release_settle",
                "C6_final_after_retreat",
            )
        )
    )
    if not has_full_chain:
        return TrialErrorBudget(
            arm_type=res.arm_type,
            condition=res.condition,
            seed=res.seed,
            executed=res.executed,
            fixture_yaw_deg=float(fixture_yaw_deg),
            calibration_chain=cal_err,
            waypoints=tuple(waypoints),
            snapshots=dict(snapshots),
            comp_fixture_target_xy_mm=None,
            comp_fixture_target_yaw_deg=None,
            comp_place_ik_xy_mm=None,
            comp_place_ik_yaw_deg=None,
            comp_place_ctrl_xy_mm=None,
            comp_place_ctrl_yaw_deg=None,
            comp_pick_and_grasp_in_hand_xy_mm=None,
            comp_pick_and_grasp_in_hand_yaw_deg=None,
            comp_in_hand_slip_xy_mm=None,
            comp_in_hand_slip_yaw_deg=None,
            comp_release_settle_shift_xy_mm=None,
            comp_release_settle_shift_yaw_deg=None,
            comp_retreat_shift_xy_mm=None,
            comp_retreat_shift_yaw_deg=None,
            grasp_closure_world_xy_mm=None,
            grasp_closure_yaw_shift_deg=None,
            lift_slip_local_xy_mm=None,
            lift_slip_yaw_deg=None,
            transit_slip_local_xy_mm=None,
            transit_slip_yaw_deg=None,
            reconstructed_final_xy_mm=None,
            reconstructed_final_yaw_deg=None,
            actual_final_xy_mm=None,
            actual_final_yaw_deg=None,
            closure_residual_xy_mm=None,
            closure_residual_yaw_deg=None,
        )

    assert cal_err is not None and place_wp is not None and res.placement is not None
    assert place_wp.ik_dxy_fix_mm is not None and place_wp.ctrl_dxy_fix_mm is not None
    assert place_wp.ik_dyaw_deg is not None and place_wp.ctrl_dyaw_deg is not None

    c1 = snapshots["C1_pre_close"]
    c2 = snapshots["C2_post_grasp_settle"]
    c3 = snapshots["C3_post_lift"]
    c4 = snapshots["C4_pre_release"]
    c5 = snapshots["C5_post_release_settle"]
    c6 = snapshots["C6_final_after_retreat"]

    fix_yaw_rad = math.radians(fixture_yaw_deg)
    rel_tool_yaw_fix = c4.tool_yaw_rad - fix_yaw_rad
    rot_rel = _rot2d(rel_tool_yaw_fix)

    # Rotate local gripper offsets into fixture XY at the moment of release (C4).
    r2 = np.array(c2.bracket_in_tool_local_xy_mm, dtype=float)
    r3 = np.array(c3.bracket_in_tool_local_xy_mm, dtype=float)
    r4 = np.array(c4.bracket_in_tool_local_xy_mm, dtype=float)

    c_fix_tgt = np.array(cal_err.fixture_target_dxy_fix_mm, dtype=float)
    c_p_ik = np.array(place_wp.ik_dxy_fix_mm, dtype=float)
    c_p_ctrl = np.array(place_wp.ctrl_dxy_fix_mm, dtype=float)
    c_in_hand_pick_grasp = rot_rel @ r2
    c_in_hand_slip = rot_rel @ (r4 - r2)
    c_rel_settle = np.array(c5.bracket_in_fixture_xy_mm, dtype=float) - np.array(
        c4.bracket_in_fixture_xy_mm, dtype=float
    )
    c_retreat = np.array(c6.bracket_in_fixture_xy_mm, dtype=float) - np.array(
        c5.bracket_in_fixture_xy_mm, dtype=float
    )

    y_fix_tgt = float(cal_err.fixture_target_dyaw_deg)
    y_p_ik = float(place_wp.ik_dyaw_deg)
    y_p_ctrl = float(place_wp.ctrl_dyaw_deg)
    y_pick_grasp = float(c2.bracket_minus_tool_yaw_deg)
    y_slip = _wrap_deg(c4.bracket_minus_tool_yaw_deg - c2.bracket_minus_tool_yaw_deg)
    y_rel_settle = _wrap_deg(c5.bracket_in_fixture_yaw_deg - c4.bracket_in_fixture_yaw_deg)
    y_retreat = _wrap_deg(c6.bracket_in_fixture_yaw_deg - c5.bracket_in_fixture_yaw_deg)

    recon_xy = c_fix_tgt + c_p_ik + c_p_ctrl + c_in_hand_pick_grasp + c_in_hand_slip + c_rel_settle + c_retreat
    recon_yaw = _wrap_deg(y_fix_tgt + y_p_ik + y_p_ctrl + y_pick_grasp + y_slip + y_rel_settle + y_retreat)

    act_xy = np.array(res.placement.actual_in_fixture_xyz_m[:2], dtype=float) * 1000.0
    act_yaw = float(res.placement.signed_yaw_error_deg)

    closure_xy = float(np.linalg.norm(recon_xy - act_xy))
    closure_yaw = abs(_wrap_deg(recon_yaw - act_yaw))

    grasp_world_xy = float(
        np.linalg.norm(np.array(c2.bracket_xyz_m[:2]) - np.array(c1.bracket_xyz_m[:2])) * 1000.0
    )
    grasp_yaw_shift = _wrap_deg(math.degrees(c2.bracket_yaw_rad - c1.bracket_yaw_rad))
    lift_slip_xy = float(np.linalg.norm(r3 - r2))
    lift_slip_yaw = _wrap_deg(c3.bracket_minus_tool_yaw_deg - c2.bracket_minus_tool_yaw_deg)
    transit_slip_xy = float(np.linalg.norm(r4 - r3))
    transit_slip_yaw = _wrap_deg(c4.bracket_minus_tool_yaw_deg - c3.bracket_minus_tool_yaw_deg)

    return TrialErrorBudget(
        arm_type=res.arm_type,
        condition=res.condition,
        seed=res.seed,
        executed=True,
        fixture_yaw_deg=float(fixture_yaw_deg),
        calibration_chain=cal_err,
        waypoints=tuple(waypoints),
        snapshots=dict(snapshots),
        comp_fixture_target_xy_mm=(float(c_fix_tgt[0]), float(c_fix_tgt[1])),
        comp_fixture_target_yaw_deg=y_fix_tgt,
        comp_place_ik_xy_mm=(float(c_p_ik[0]), float(c_p_ik[1])),
        comp_place_ik_yaw_deg=y_p_ik,
        comp_place_ctrl_xy_mm=(float(c_p_ctrl[0]), float(c_p_ctrl[1])),
        comp_place_ctrl_yaw_deg=y_p_ctrl,
        comp_pick_and_grasp_in_hand_xy_mm=(
            float(c_in_hand_pick_grasp[0]),
            float(c_in_hand_pick_grasp[1]),
        ),
        comp_pick_and_grasp_in_hand_yaw_deg=y_pick_grasp,
        comp_in_hand_slip_xy_mm=(float(c_in_hand_slip[0]), float(c_in_hand_slip[1])),
        comp_in_hand_slip_yaw_deg=y_slip,
        comp_release_settle_shift_xy_mm=(float(c_rel_settle[0]), float(c_rel_settle[1])),
        comp_release_settle_shift_yaw_deg=y_rel_settle,
        comp_retreat_shift_xy_mm=(float(c_retreat[0]), float(c_retreat[1])),
        comp_retreat_shift_yaw_deg=y_retreat,
        grasp_closure_world_xy_mm=grasp_world_xy,
        grasp_closure_yaw_shift_deg=grasp_yaw_shift,
        lift_slip_local_xy_mm=lift_slip_xy,
        lift_slip_yaw_deg=lift_slip_yaw,
        transit_slip_local_xy_mm=transit_slip_xy,
        transit_slip_yaw_deg=transit_slip_yaw,
        reconstructed_final_xy_mm=(float(recon_xy[0]), float(recon_xy[1])),
        reconstructed_final_yaw_deg=recon_yaw,
        actual_final_xy_mm=(float(act_xy[0]), float(act_xy[1])),
        actual_final_yaw_deg=act_yaw,
        closure_residual_xy_mm=closure_xy,
        closure_residual_yaw_deg=closure_yaw,
    )


class FixtureErrorBudgetInstrumentor:
    """Non-invasive runtime instrumentor wrapping ``FixtureTaskCell`` for M14 diagnosis."""

    def __init__(self, cell: FixtureTaskCell) -> None:
        self.cell = cell

    def run_instrumented_trial(
        self,
        bracket_xy_m: Sequence[float] = (0.46, -0.10),
        bracket_yaw_deg: float = 0.0,
        fixture_yaw_deg: float = 0.0,
        condition: str = "randomised_yaw",
        seed: int = 0,
    ) -> tuple[FixtureTrialResult, TrialErrorBudget]:
        """Run ``cell.run_trial`` verbatim while capturing full M14 diagnostic telemetry."""
        cell = self.cell
        fix_yaw_rad = math.radians(fixture_yaw_deg)
        half_h = float(cell.bracket_cfg["half_height_m"])

        waypoints: list[WaypointErrorRecord] = []
        snapshots: dict[str, ContactStateSnapshot] = {}
        cal_holder: dict[str, Any] = {
            "true_tree": None,
            "extr_err_mm": 0.0,
            "bracket_est": None,
            "marker_est": None,
            "cal_err": None,
        }
        state_flags: dict[str, int] = {
            "move_idx": 0,
            "open_idx": 0,
            "wait_idx": 0,
        }

        orig_capture_rgbd = cell.camera.capture_rgbd
        orig_est_bracket = cell.localiser.estimate_bracket_pose
        orig_est_marker = cell.localiser.estimate_marker_pose
        orig_move_to_pose = cell._move_to_pose  # noqa: SLF001
        orig_grip_close = cell.gripper.close
        orig_grip_open = cell.gripper.open
        orig_step_wait = cell._step_wait  # noqa: SLF001

        def _wrap_capture(data: mujoco.MjData, include_segmentation: bool = False):
            frame = orig_capture_rgbd(data, include_segmentation=include_segmentation)
            tree = InspectionFrameTree.from_mujoco(
                cell.model,
                cell.data,
                fixture_body=str(cell.fixture_cfg["body_name"]),
                marker_body=str(cell.fixture_cfg["marker_body_name"]),
                component_body=str(cell.bracket_cfg["body_name"]),
            )
            cal_holder["true_tree"] = tree
            T_w_cam_tree = tree.T_world_base @ tree.T_base_camera
            extr_diff = np.linalg.norm(
                T_w_cam_tree.matrix - np.asarray(frame.extrinsics.T_world_camera, dtype=float)
            )
            cal_holder["extr_err_mm"] = float(extr_diff * 1000.0)
            snapshots["C0_pre_observe"] = _capture_snapshot(cell, "C0_pre_observe", tree.T_world_fixture, half_h)
            return frame

        def _wrap_est_bracket(frame):
            est = orig_est_bracket(frame)
            cal_holder["bracket_est"] = est
            return est

        def _wrap_est_marker(frame):
            est = orig_est_marker(frame)
            cal_holder["marker_est"] = est
            tree: InspectionFrameTree | None = cal_holder["true_tree"]
            b_est = cal_holder["bracket_est"]
            if tree is not None and b_est is not None and b_est.found and b_est.position_world_m is not None:
                b_true = tree.T_world_component
                assert b_true is not None and b_est.yaw_rad is not None
                b_dxy_fix = _to_fixture_xy_mm(b_est.position_world_m[:2] - b_true.translation_m[:2], fix_yaw_rad)
                b_dz = float((b_est.position_world_m[2] - b_true.translation_m[2]) * 1000.0)
                b_dyaw = _wrap_deg(math.degrees(b_est.yaw_rad - b_true.yaw_rad))

                m_true_base = tree.T_base_marker
                T_w_m_true = tree.T_world_base @ m_true_base
                if est.found and est.position_world_m is not None and est.yaw_rad is not None and est.T_camera_marker is not None:
                    m_dxy_fix = _to_fixture_xy_mm(
                        est.position_world_m[:2] - T_w_m_true.translation_m[:2], fix_yaw_rad
                    )
                    m_dz = float((est.position_world_m[2] - T_w_m_true.translation_m[2]) * 1000.0)
                    m_dyaw = _wrap_deg(math.degrees(est.yaw_rad - T_w_m_true.yaw_rad))

                    T_w_f_est = tree.T_world_base @ tree.fixture_from_camera_marker(est.T_camera_marker)
                    T_w_f_true = tree.T_world_fixture
                    f_dxy_fix = _to_fixture_xy_mm(
                        T_w_f_est.translation_m[:2] - T_w_f_true.translation_m[:2], fix_yaw_rad
                    )
                    f_dz = float((T_w_f_est.translation_m[2] - T_w_f_true.translation_m[2]) * 1000.0)
                    f_dyaw = _wrap_deg(math.degrees(T_w_f_est.yaw_rad - T_w_f_true.yaw_rad))
                    cal_holder["cal_err"] = CalibrationChainError(
                        extrinsic_tree_consistency_mm=float(cal_holder["extr_err_mm"]),
                        bracket_perc_dxy_fix_mm=(float(b_dxy_fix[0]), float(b_dxy_fix[1])),
                        bracket_perc_xy_mm=float(np.linalg.norm(b_dxy_fix)),
                        bracket_perc_dz_mm=b_dz,
                        bracket_perc_dyaw_deg=b_dyaw,
                        bracket_datum_detected=bool(b_est.datum_detected),
                        bracket_pixel_count=int(b_est.pixel_count),
                        marker_found=True,
                        marker_perc_dxy_fix_mm=(float(m_dxy_fix[0]), float(m_dxy_fix[1])),
                        marker_perc_xy_mm=float(np.linalg.norm(m_dxy_fix)),
                        marker_perc_dz_mm=m_dz,
                        marker_perc_dyaw_deg=m_dyaw,
                        marker_pixel_count=int(est.pixel_count),
                        fixture_target_dxy_fix_mm=(float(f_dxy_fix[0]), float(f_dxy_fix[1])),
                        fixture_target_xy_mm=float(np.linalg.norm(f_dxy_fix)),
                        fixture_target_dz_mm=f_dz,
                        fixture_target_dyaw_deg=f_dyaw,
                    )
                else:
                    cal_holder["cal_err"] = CalibrationChainError(
                        extrinsic_tree_consistency_mm=float(cal_holder["extr_err_mm"]),
                        bracket_perc_dxy_fix_mm=(float(b_dxy_fix[0]), float(b_dxy_fix[1])),
                        bracket_perc_xy_mm=float(np.linalg.norm(b_dxy_fix)),
                        bracket_perc_dz_mm=b_dz,
                        bracket_perc_dyaw_deg=b_dyaw,
                        bracket_datum_detected=bool(b_est.datum_detected),
                        bracket_pixel_count=int(b_est.pixel_count),
                        marker_found=False,
                        marker_perc_dxy_fix_mm=None,
                        marker_perc_xy_mm=None,
                        marker_perc_dz_mm=None,
                        marker_perc_dyaw_deg=None,
                        marker_pixel_count=int(est.pixel_count),
                        fixture_target_dxy_fix_mm=(0.0, 0.0),
                        fixture_target_xy_mm=0.0,
                        fixture_target_dz_mm=0.0,
                        fixture_target_dyaw_deg=0.0,
                    )
            return est

        def _wrap_move_to_pose(
            target_xyz_m: np.ndarray,
            target_yaw_rad: float,
            duration_s: float,
            abort_on_collision: bool = True,
            viewer: Any = None,
            realtime: bool = False,
            max_joint_speed_rad_s: float | None = None,
        ) -> tuple[bool, int, str]:
            idx = state_flags["move_idx"]
            stage = WAYPOINT_STAGES[idx] if idx < len(WAYPOINT_STAGES) else f"EXTRA_{idx}"
            state_flags["move_idx"] = idx + 1

            captured: dict[str, Any] = {}
            orig_solve = cell._solve_waypoint  # noqa: SLF001
            orig_ctrl_move = cell.controller.move_to_rad

            def _once_solve(t_xyz, t_yaw):
                ok_s, q_t, r_s = orig_solve(t_xyz, t_yaw)
                captured["ok_solve"] = ok_s
                captured["q_target"] = None if q_t is None else q_t.copy()
                return ok_s, q_t, r_s

            def _once_ctrl(q_t, **kwargs):
                mv: MoveResult = orig_ctrl_move(q_t, **kwargs)
                captured["move_res"] = mv
                return mv

            cell._solve_waypoint = _once_solve  # type: ignore[method-assign] # noqa: SLF001
            cell.controller.move_to_rad = _once_ctrl  # type: ignore[method-assign]
            try:
                ok_m, steps_m, reason_m = orig_move_to_pose(
                    target_xyz_m,
                    target_yaw_rad,
                    duration_s,
                    abort_on_collision=abort_on_collision,
                    viewer=viewer,
                    realtime=realtime,
                    max_joint_speed_rad_s=max_joint_speed_rad_s,
                )
            finally:
                cell._solve_waypoint = orig_solve  # type: ignore[method-assign] # noqa: SLF001
                cell.controller.move_to_rad = orig_ctrl_move  # type: ignore[method-assign]

            q_target = captured.get("q_target")
            mv: MoveResult | None = captured.get("move_res")
            if q_target is not None:
                ik_xyz, ik_rot = cell.fk.evaluate_pose(q_target)
                ik_yaw, ik_tilt = _tool_yaw_and_tilt_deg(ik_rot)
                ik_dxy = _to_fixture_xy_mm(ik_xyz[:2] - target_xyz_m[:2], fix_yaw_rad)
                ik_dz = float((ik_xyz[2] - target_xyz_m[2]) * 1000.0)
                ik_dyaw = _wrap_deg(math.degrees(ik_yaw - target_yaw_rad))
                # Do NOT touch data.ctrl; read live data after controller call.
                ach_xyz, ach_yaw, ach_tilt = _read_tool_world_pose(cell)
                ctrl_dxy = _to_fixture_xy_mm(ach_xyz[:2] - ik_xyz[:2], fix_yaw_rad)
                ctrl_dz = float((ach_xyz[2] - ik_xyz[2]) * 1000.0)
                ctrl_dyaw = _wrap_deg(math.degrees(ach_yaw - ik_yaw))
                tot_dxy = _to_fixture_xy_mm(ach_xyz[:2] - target_xyz_m[:2], fix_yaw_rad)
                tot_dz = float((ach_xyz[2] - target_xyz_m[2]) * 1000.0)
                tot_dyaw = _wrap_deg(math.degrees(ach_yaw - target_yaw_rad))
                vel_max = float(np.max(np.abs(cell.controller.get_actual_joint_velocities_rad_s())))
                waypoints.append(
                    WaypointErrorRecord(
                        stage=stage,
                        cmd_xyz_m=(float(target_xyz_m[0]), float(target_xyz_m[1]), float(target_xyz_m[2])),
                        cmd_yaw_deg=math.degrees(target_yaw_rad),
                        ik_converged=True,
                        ik_dxy_fix_mm=(float(ik_dxy[0]), float(ik_dxy[1])),
                        ik_xy_err_mm=float(np.linalg.norm(ik_dxy)),
                        ik_dz_mm=ik_dz,
                        ik_dyaw_deg=ik_dyaw,
                        ik_tilt_deg=ik_tilt,
                        ctrl_dxy_fix_mm=(float(ctrl_dxy[0]), float(ctrl_dxy[1])),
                        ctrl_xy_err_mm=float(np.linalg.norm(ctrl_dxy)),
                        ctrl_dz_mm=ctrl_dz,
                        ctrl_dyaw_deg=ctrl_dyaw,
                        ctrl_tilt_deg=ach_tilt - ik_tilt,
                        achieved_tilt_deg=ach_tilt,
                        total_dxy_fix_mm=(float(tot_dxy[0]), float(tot_dxy[1])),
                        total_xy_err_mm=float(np.linalg.norm(tot_dxy)),
                        total_dz_mm=tot_dz,
                        total_dyaw_deg=tot_dyaw,
                        max_joint_err_rad=None if mv is None else float(mv.max_error_rad),
                        joint_tracking_err_rad=None if mv is None else tuple(float(v) for v in mv.tracking_error_rad),
                        end_joint_vel_max_rad_s=vel_max,
                        settled_within_tol=None if mv is None else bool(mv.success),
                        steps_executed=int(steps_m),
                        aborted=not ok_m,
                    )
                )
            else:
                waypoints.append(
                    WaypointErrorRecord(
                        stage=stage,
                        cmd_xyz_m=(float(target_xyz_m[0]), float(target_xyz_m[1]), float(target_xyz_m[2])),
                        cmd_yaw_deg=math.degrees(target_yaw_rad),
                        ik_converged=False,
                        ik_dxy_fix_mm=None,
                        ik_xy_err_mm=None,
                        ik_dz_mm=None,
                        ik_dyaw_deg=None,
                        ik_tilt_deg=None,
                        ctrl_dxy_fix_mm=None,
                        ctrl_xy_err_mm=None,
                        ctrl_dz_mm=None,
                        ctrl_dyaw_deg=None,
                        ctrl_tilt_deg=None,
                        achieved_tilt_deg=None,
                        total_dxy_fix_mm=None,
                        total_xy_err_mm=None,
                        total_dz_mm=None,
                        total_dyaw_deg=None,
                        max_joint_err_rad=None,
                        joint_tracking_err_rad=None,
                        end_joint_vel_max_rad_s=None,
                        settled_within_tol=None,
                        steps_executed=0,
                        aborted=True,
                    )
                )

            tree = cal_holder["true_tree"]
            if ok_m and tree is not None:
                if stage == "PICK_DESCEND":
                    snapshots["C1_pre_close"] = _capture_snapshot(cell, "C1_pre_close", tree.T_world_fixture, half_h)
                elif stage == "PICK_LIFT":
                    snapshots["C3_post_lift"] = _capture_snapshot(cell, "C3_post_lift", tree.T_world_fixture, half_h)
                elif stage == "PLACE_DESCEND":
                    snapshots["C4_pre_release"] = _capture_snapshot(cell, "C4_pre_release", tree.T_world_fixture, half_h)
            return ok_m, steps_m, reason_m

        def _wrap_grip_open(*args, **kwargs):
            oidx = state_flags["open_idx"]
            state_flags["open_idx"] = oidx + 1
            res_g = orig_grip_open(*args, **kwargs)
            tree = cal_holder["true_tree"]
            if oidx == 1 and tree is not None:
                snapshots["C4b_after_open_before_settle"] = _capture_snapshot(
                    cell, "C4b_after_open_before_settle", tree.T_world_fixture, half_h
                )
            return res_g

        def _wrap_step_wait(steps: int, viewer: Any = None, realtime: bool = False) -> int:
            widx = state_flags["wait_idx"]
            state_flags["wait_idx"] = widx + 1
            res_w = orig_step_wait(steps, viewer=viewer, realtime=realtime)
            tree = cal_holder["true_tree"]
            if tree is not None:
                if widx == 0:
                    snapshots["C2_post_grasp_settle"] = _capture_snapshot(
                        cell, "C2_post_grasp_settle", tree.T_world_fixture, half_h
                    )
                elif widx == 1:
                    snapshots["C5_post_release_settle"] = _capture_snapshot(
                        cell, "C5_post_release_settle", tree.T_world_fixture, half_h
                    )
            return res_w

        cell.camera.capture_rgbd = _wrap_capture  # type: ignore[method-assign]
        cell.localiser.estimate_bracket_pose = _wrap_est_bracket  # type: ignore[method-assign]
        cell.localiser.estimate_marker_pose = _wrap_est_marker  # type: ignore[method-assign]
        cell._move_to_pose = _wrap_move_to_pose  # type: ignore[method-assign] # noqa: SLF001
        cell.gripper.open = _wrap_grip_open  # type: ignore[method-assign]
        cell._step_wait = _wrap_step_wait  # type: ignore[method-assign] # noqa: SLF001
        try:
            trial_res = cell.run_trial(
                bracket_xy_m=bracket_xy_m,
                bracket_yaw_deg=bracket_yaw_deg,
                fixture_yaw_deg=fixture_yaw_deg,
                condition=condition,
                seed=seed,
            )
            tree = cal_holder["true_tree"]
            if tree is not None:
                snapshots["C6_final_after_retreat"] = _capture_snapshot(
                    cell, "C6_final_after_retreat", tree.T_world_fixture, half_h
                )
        finally:
            cell.camera.capture_rgbd = orig_capture_rgbd  # type: ignore[method-assign]
            cell.localiser.estimate_bracket_pose = orig_est_bracket  # type: ignore[method-assign]
            cell.localiser.estimate_marker_pose = orig_est_marker  # type: ignore[method-assign]
            cell._move_to_pose = orig_move_to_pose  # type: ignore[method-assign] # noqa: SLF001
            cell.gripper.close = orig_grip_close  # type: ignore[method-assign]
            cell.gripper.open = orig_grip_open  # type: ignore[method-assign]
            cell._step_wait = orig_step_wait  # type: ignore[method-assign] # noqa: SLF001

        budget = decompose_trial_error_budget(
            res=trial_res,
            cal_err=cal_holder["cal_err"],
            waypoints=waypoints,
            snapshots=snapshots,
            fixture_yaw_deg=fixture_yaw_deg,
        )
        return trial_res, budget
