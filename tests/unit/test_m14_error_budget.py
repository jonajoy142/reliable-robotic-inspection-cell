"""Unit tests for M14 Phase 1 non-invasive precision error-budget instrumentation."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

_ROOT_DIR = Path(__file__).resolve().parents[2]
_SRC_DIR = _ROOT_DIR / "src"
for _p in (_SRC_DIR, _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from application import FixtureTaskCell, FixtureTrialResult, sample_bracket_pose  # noqa: E402
from evaluation import (  # noqa: E402
    CalibrationChainError,
    ContactStateSnapshot,
    FixtureErrorBudgetInstrumentor,
    WaypointErrorRecord,
    decompose_trial_error_budget,
)
from manipulation import FixturePlacementMetrics  # noqa: E402
from perception import CameraExtrinsics, CameraIntrinsics, RGBDFrame, TransformSE3  # noqa: E402


class TestM14ErrorBudget(unittest.TestCase):
    """Verify exact telescoping identity, live non-invasive hooks, and M13 artifact parity."""

    def test_decompose_trial_error_budget_telescoping_identity_rotated_fixture(self) -> None:
        fixture_yaw_deg = 32.5
        fix_yaw_rad = math.radians(fixture_yaw_deg)

        # True fixture at (0.48, 0.24) yaw 32.5 deg; build consistent synthetic chain.
        T_w_f = TransformSE3.from_xyz_yaw("world", "fixture", (0.48, 0.24, 0.35), fix_yaw_rad)

        # Perturbations at each stage in fixture / tool frames:
        fix_tgt_fix_mm = np.array([1.2, -1.8])
        fix_tgt_dyaw_deg = 0.85
        place_ik_fix_mm = np.array([-0.03, 0.04])
        place_ik_dyaw_deg = -0.02
        place_ctrl_fix_mm = np.array([0.45, 0.65])
        place_ctrl_dyaw_deg = 0.12

        # Achieved tool yaw in world frame at C4 release
        tool_yaw_c4_rad = fix_yaw_rad + math.radians(fix_tgt_dyaw_deg + place_ik_dyaw_deg + place_ctrl_dyaw_deg)
        c, s = math.cos(tool_yaw_c4_rad - fix_yaw_rad), math.sin(tool_yaw_c4_rad - fix_yaw_rad)
        rot_rel = np.array([[c, -s], [s, c]], dtype=float)

        # Tool achieved XY in fixture frame (mm)
        tool_c4_fix_mm = fix_tgt_fix_mm + place_ik_fix_mm + place_ctrl_fix_mm

        # In-hand bracket local offsets at C2, C3, C4
        r2_local_mm = np.array([0.35, -0.25])
        r3_local_mm = np.array([0.50, -0.10])
        r4_local_mm = np.array([0.85, 0.20])
        yaw_in_hand_c2_deg = 0.15
        yaw_in_hand_c3_deg = 0.25
        yaw_in_hand_c4_deg = 0.40

        b_c4_fix_mm = tool_c4_fix_mm + rot_rel @ r4_local_mm
        b_c4_yaw_deg = math.degrees(tool_yaw_c4_rad - fix_yaw_rad) + yaw_in_hand_c4_deg

        # Release settle & retreat shifts in fixture frame
        b_c5_fix_mm = b_c4_fix_mm + np.array([-0.20, 0.30])
        b_c5_yaw_deg = b_c4_yaw_deg - 0.08
        b_c6_fix_mm = b_c5_fix_mm + np.array([0.05, -0.02])
        b_c6_yaw_deg = b_c5_yaw_deg + 0.01

        def _snap(name: str, b_fix_mm: np.ndarray, b_fix_yaw: float, r_loc_mm: np.ndarray, rel_yaw: float, tool_yaw: float) -> ContactStateSnapshot:
            b_w = T_w_f.transform_point([b_fix_mm[0] / 1000.0, b_fix_mm[1] / 1000.0, 0.016])
            return ContactStateSnapshot(
                checkpoint=name,
                bracket_xyz_m=(float(b_w[0]), float(b_w[1]), 0.366),
                bracket_yaw_rad=fix_yaw_rad + math.radians(b_fix_yaw),
                bracket_tilt_deg=0.05,
                bracket_speed_m_s=0.001,
                tool_xyz_m=(float(b_w[0]), float(b_w[1]), 0.380),
                tool_yaw_rad=tool_yaw,
                tool_tilt_deg=0.05,
                bracket_in_tool_local_xy_mm=(float(r_loc_mm[0]), float(r_loc_mm[1])),
                bracket_minus_tool_yaw_deg=rel_yaw,
                bracket_in_fixture_xy_mm=(float(b_fix_mm[0]), float(b_fix_mm[1])),
                bracket_in_fixture_z_err_mm=0.0,
                bracket_in_fixture_yaw_deg=b_fix_yaw,
                gripper_opening_m=0.036,
                left_finger_contact=True,
                right_finger_contact=True,
                support_contact=True,
                fixture_rail_contact=False,
            )

        snaps = {
            "C1_pre_close": _snap("C1_pre_close", np.array([0.0, 0.0]), 0.0, np.array([0.1, 0.2]), 0.05, 0.5),
            "C2_post_grasp_settle": _snap("C2_post_grasp_settle", np.array([0.0, 0.0]), 0.0, r2_local_mm, yaw_in_hand_c2_deg, 0.5),
            "C3_post_lift": _snap("C3_post_lift", np.array([0.0, 0.0]), 0.0, r3_local_mm, yaw_in_hand_c3_deg, 0.5),
            "C4_pre_release": _snap("C4_pre_release", b_c4_fix_mm, b_c4_yaw_deg, r4_local_mm, yaw_in_hand_c4_deg, tool_yaw_c4_rad),
            "C5_post_release_settle": _snap("C5_post_release_settle", b_c5_fix_mm, b_c5_yaw_deg, np.array([0.0, 0.0]), 0.0, tool_yaw_c4_rad),
            "C6_final_after_retreat": _snap("C6_final_after_retreat", b_c6_fix_mm, b_c6_yaw_deg, np.array([0.0, 0.0]), 0.0, 0.0),
        }

        cal = CalibrationChainError(
            extrinsic_tree_consistency_mm=0.0,
            bracket_perc_dxy_fix_mm=(0.2, -0.3),
            bracket_perc_xy_mm=math.hypot(0.2, 0.3),
            bracket_perc_dz_mm=0.1,
            bracket_perc_dyaw_deg=-0.5,
            bracket_datum_detected=True,
            bracket_pixel_count=200,
            marker_found=True,
            marker_perc_dxy_fix_mm=(0.3, -0.1),
            marker_perc_xy_mm=math.hypot(0.3, 0.1),
            marker_perc_dz_mm=0.0,
            marker_perc_dyaw_deg=0.85,
            marker_pixel_count=150,
            fixture_target_dxy_fix_mm=(float(fix_tgt_fix_mm[0]), float(fix_tgt_fix_mm[1])),
            fixture_target_xy_mm=float(np.linalg.norm(fix_tgt_fix_mm)),
            fixture_target_dz_mm=0.0,
            fixture_target_dyaw_deg=fix_tgt_dyaw_deg,
        )
        wp = WaypointErrorRecord(
            stage="PLACE_DESCEND",
            cmd_xyz_m=(0.48, 0.24, 0.38),
            cmd_yaw_deg=fixture_yaw_deg,
            ik_converged=True,
            ik_dxy_fix_mm=(float(place_ik_fix_mm[0]), float(place_ik_fix_mm[1])),
            ik_xy_err_mm=float(np.linalg.norm(place_ik_fix_mm)),
            ik_dz_mm=0.0,
            ik_dyaw_deg=place_ik_dyaw_deg,
            ik_tilt_deg=0.05,
            ctrl_dxy_fix_mm=(float(place_ctrl_fix_mm[0]), float(place_ctrl_fix_mm[1])),
            ctrl_xy_err_mm=float(np.linalg.norm(place_ctrl_fix_mm)),
            ctrl_dz_mm=0.0,
            ctrl_dyaw_deg=place_ctrl_dyaw_deg,
            ctrl_tilt_deg=0.02,
            achieved_tilt_deg=0.07,
            total_dxy_fix_mm=(float(place_ik_fix_mm[0] + place_ctrl_fix_mm[0]), float(place_ik_fix_mm[1] + place_ctrl_fix_mm[1])),
            total_xy_err_mm=float(np.linalg.norm(place_ik_fix_mm + place_ctrl_fix_mm)),
            total_dz_mm=0.0,
            total_dyaw_deg=place_ik_dyaw_deg + place_ctrl_dyaw_deg,
            max_joint_err_rad=0.002,
            joint_tracking_err_rad=(0.001, -0.002, -0.001, 0.0, 0.0, 0.0),
            end_joint_vel_max_rad_s=0.001,
            settled_within_tol=True,
            steps_executed=500,
            aborted=False,
        )
        metrics = FixturePlacementMetrics(
            xy_error_mm=float(np.linalg.norm(b_c6_fix_mm)),
            z_error_mm=0.0,
            translation_error_mm=float(np.linalg.norm(b_c6_fix_mm)),
            signed_yaw_error_deg=b_c6_yaw_deg,
            tilt_error_deg=0.05,
            total_orientation_error_deg=abs(b_c6_yaw_deg),
            settled_speed_m_s=0.001,
            in_support_contact=True,
            clearance_pass={"5.0mm": True, "2.0mm": True, "1.0mm": False, "0.5mm": False},
            tight_yaw_clearance_pass={"5.0mm": True, "2.0mm": True, "1.0mm": False, "0.5mm": False},
            actual_in_fixture_xyz_m=(float(b_c6_fix_mm[0] / 1000.0), float(b_c6_fix_mm[1] / 1000.0), 0.016),
        )
        trial_res = FixtureTrialResult(
            arm_type="6dof",
            condition="randomised_yaw",
            seed=99,
            initial_bracket_xyz_m=(0.45, -0.08, 0.366),
            initial_bracket_yaw_deg=15.0,
            target_fixture_xyz_m=(0.48, 0.24, 0.35),
            target_fixture_yaw_deg=fixture_yaw_deg,
            perceived_bracket_xyz_m=(0.45, -0.08, 0.366),
            perceived_bracket_yaw_deg=15.0,
            perceived_marker_xyz_m=(0.37, 0.24, 0.351),
            perceived_marker_yaw_deg=fixture_yaw_deg,
            perception_xy_error_mm=0.36,
            perception_yaw_error_deg=-0.5,
            executed=True,
            abort_reason=None,
            placement=metrics,
            elapsed_steps=2000,
        )

        budget = decompose_trial_error_budget(
            res=trial_res,
            cal_err=cal,
            waypoints=[wp],
            snapshots=snaps,
            fixture_yaw_deg=fixture_yaw_deg,
        )
        self.assertLess(budget.closure_residual_xy_mm, 1e-12)
        self.assertLess(budget.closure_residual_yaw_deg, 1e-12)

    def test_instrumentor_wraps_and_restores_fixture_cell_without_gl(self) -> None:
        """Exercise full MuJoCo instrumentation using a synthetic camera capture stub (no CGL)."""
        cell = FixtureTaskCell(arm_type="6dof")
        xy_m, yaw_deg = sample_bracket_pose("aligned_yaw", seed=7)

        intr = CameraIntrinsics.from_mujoco(cell.model, "overhead_rgbd_camera", 64, 48)
        extr = CameraExtrinsics.from_mujoco(cell.model, cell.data, "overhead_rgbd_camera")

        # Provide an empty-pixel dummy frame that returns an exact estimate so we test arm + snapshot hooks.
        def _fake_capture(data: mujoco.MjData, include_segmentation: bool = False) -> RGBDFrame:
            return RGBDFrame(
                rgb=np.zeros((48, 64, 3), dtype=np.uint8),
                depth_m=np.full((48, 64), 1.0, dtype=np.float32),
                valid_mask=np.ones((48, 64), dtype=bool),
                segmentation=None,
                intrinsics=intr,
                extrinsics=extr,
            )

        from perception.bracket_localisation import BracketPoseEstimate, MarkerPoseEstimate

        def _fake_b_est(_frame: RGBDFrame) -> BracketPoseEstimate:
            return BracketPoseEstimate(
                found=True,
                position_world_m=np.array([xy_m[0], xy_m[1], 0.366], dtype=float),
                yaw_rad=math.radians(yaw_deg),
                datum_detected=True,
                pixel_count=120,
                datum_pixel_count=12,
                reason="synthetic",
            )

        def _fake_m_est(frame: RGBDFrame) -> MarkerPoseEstimate:
            t_w_cam = TransformSE3("world", "camera", frame.extrinsics.T_world_camera)
            t_w_m = TransformSE3.from_xyz_yaw("world", "reference_marker", (0.37, 0.24, 0.351), 0.0)
            return MarkerPoseEstimate(
                found=True,
                position_world_m=np.array([0.37, 0.24, 0.351], dtype=float),
                yaw_rad=0.0,
                T_camera_marker=t_w_cam.inverse() @ t_w_m,
                pixel_count=100,
                reason="synthetic",
            )

        cell.camera.capture_rgbd = _fake_capture  # type: ignore[method-assign]
        cell.localiser.estimate_bracket_pose = _fake_b_est  # type: ignore[method-assign]
        cell.localiser.estimate_marker_pose = _fake_m_est  # type: ignore[method-assign]

        inst = FixtureErrorBudgetInstrumentor(cell)
        orig_move_pose = cell._move_to_pose  # noqa: SLF001
        res, budget = inst.run_instrumented_trial(
            bracket_xy_m=xy_m,
            bracket_yaw_deg=yaw_deg,
            fixture_yaw_deg=0.0,
            condition="aligned_yaw",
            seed=7,
        )
        # Ensure original methods are cleanly restored after instrumented run.
        self.assertEqual(cell._move_to_pose, orig_move_pose)  # noqa: SLF001
        self.assertTrue(res.executed)
        self.assertEqual(len(budget.waypoints), 6)
        self.assertLess(budget.closure_residual_xy_mm, 1e-9)
        self.assertLess(budget.closure_residual_yaw_deg, 1e-9)
        self.assertIsNotNone(budget.calibration_chain)
        assert budget.calibration_chain is not None
        self.assertLess(budget.calibration_chain.fixture_target_xy_mm, 1e-9)

    def test_saved_m14_error_budget_matches_m13_results_and_closes_identically(self) -> None:
        m13_path = _ROOT_DIR / "benchmarks" / "m13_fixture_results.json"
        m14_path = _ROOT_DIR / "benchmarks" / "m14_baseline_error_budget.json"
        self.assertTrue(m14_path.exists(), "Run experiments/run_m14_error_budget.py first")

        m13 = json.loads(m13_path.read_text(encoding="utf-8"))
        m14 = json.loads(m14_path.read_text(encoding="utf-8"))
        self.assertTrue(m14["reproduced_m13_match"])
        self.assertEqual(len(m14["trials"]), 40)
        self.assertEqual(len(m14["summary"]), 4)

        ref_map = {(t["arm_type"], t["condition"], int(t["seed"])): t for t in m13["trials"]}
        for t in m14["trials"]:
            ref = ref_map[(t["arm_type"], t["condition"], int(t["seed"]))]
            self.assertAlmostEqual(t["final_xy_mm"], ref["placement"]["xy_error_mm"], places=3)
            self.assertAlmostEqual(t["final_signed_yaw_deg"], ref["placement"]["signed_yaw_error_deg"], places=3)
            self.assertLess(t["closure_residual_xy_mm"], 1e-6)
            self.assertLess(t["closure_residual_yaw_deg"], 1e-6)

        for s in m14["summary"]:
            self.assertEqual(s["sub_metrics"]["extrinsic_tree_consistency_mm"], 0.0)
            self.assertLess(s["closure_residual_max_xy_mm"], 1e-6)
            self.assertLess(s["closure_residual_max_yaw_deg"], 1e-6)


if __name__ == "__main__":
    unittest.main()
