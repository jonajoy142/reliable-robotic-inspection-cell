"""Regression tests for M14 Phase A SE(2) fixture reference-marker localisation."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

_ROOT_DIR = Path(__file__).resolve().parents[2]
_SRC_DIR = _ROOT_DIR / "src"
for _p in (_SRC_DIR, _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from application import FixtureTaskCell  # noqa: E402
from perception import (  # noqa: E402
    BracketLocaliser,
    CameraExtrinsics,
    CameraIntrinsics,
    RGBDFrame,
    TransformSE3,
)


def _render_synthetic_marker_frame(
    intr: CameraIntrinsics,
    extr: CameraExtrinsics,
    marker_xy: tuple[float, float],
    marker_yaw_deg: float,
    surface_z_m: float = 0.352,
    depth_noise_std_m: float = 0.0,
    rgb_noise_std: float = 0.0,
    seed: int = 0,
) -> RGBDFrame:
    """Render an anti-aliased 4x4 supersampled synthetic marker RGB-D frame (no CGL)."""
    w, h = intr.width, intr.height
    rgb = np.tile(np.array([101.0, 108.0, 120.0]), (h, w, 1))
    depth = np.full((h, w), 1.45 - 0.350, dtype=np.float32)

    t_c_w = np.linalg.inv(extr.T_world_camera)
    m_c = t_c_w @ np.array([marker_xy[0], marker_xy[1], surface_z_m, 1.0])
    uc = int(round(intr.fx * (m_c[0] / m_c[2]) + intr.cx))
    vc = int(round(intr.fy * (m_c[1] / m_c[2]) + intr.cy))
    u0, u1 = max(0, uc - 28), min(w, uc + 29)
    v0, v1 = max(0, vc - 28), min(h, vc + 29)

    yaw = math.radians(marker_yaw_deg)
    c_y, s_y = math.cos(yaw), math.sin(yaw)

    # 4x4 subpixel grid per image pixel to realistically model partial-volume edges
    sub = np.array([-0.375, -0.125, 0.125, 0.375])
    cam_o = extr.T_world_camera[:3, 3]
    opt_z = extr.T_world_camera[:3, 2]
    for v in range(v0, v1):
        for u in range(u0, u1):
            acc_rgb = np.zeros(3, dtype=float)
            acc_z = 0.0
            for dv in sub:
                for du in sub:
                    # Exact ray-plane intersection in OpenCV optical frame (+Z forward, +Y down)
                    xc_n = (u + du - intr.cx) / intr.fx
                    yc_n = (v + dv - intr.cy) / intr.fy
                    ray_c = np.array([xc_n, yc_n, 1.0], dtype=float)
                    ray_w = extr.T_world_camera[:3, :3] @ ray_c
                    t_hit = (surface_z_m - cam_o[2]) / ray_w[2]
                    pt_w = cam_o + t_hit * ray_w
                    dx, dy = pt_w[0] - marker_xy[0], pt_w[1] - marker_xy[1]
                    lx = c_y * dx + s_y * dy
                    ly = -s_y * dx + c_y * dy

                    if abs(lx) <= 0.030 and abs(ly) <= 0.030:
                        if abs(abs(lx) - 0.026) <= 0.004:
                            col = np.array([42.0, 42.0, 42.0])
                        elif (abs(lx - 0.014) <= 0.007 and abs(ly) <= 0.012) or (
                            abs(lx + 0.012) <= 0.007 and abs(ly - 0.012) <= 0.007
                        ):
                            col = np.array([50.0, 215.0, 95.0])
                        else:
                            col = np.array([245.0, 245.0, 245.0])
                        acc_z += float(np.dot(pt_w - cam_o, opt_z))
                    else:
                        col = np.array([101.0, 108.0, 120.0])
                        acc_z += 1.45 - 0.350
                    acc_rgb += col
            rgb[v, u] = acc_rgb / 16.0
            depth[v, u] = np.float32(acc_z / 16.0)

    rng = np.random.default_rng(seed)
    if rgb_noise_std > 0.0:
        rgb = np.clip(rgb + rng.normal(0.0, rgb_noise_std, rgb.shape), 0.0, 255.0)
    if depth_noise_std_m > 0.0:
        depth = (depth + rng.normal(0.0, depth_noise_std_m, depth.shape)).astype(np.float32)

    return RGBDFrame(
        rgb=rgb.astype(np.uint8),
        depth_m=depth,
        valid_mask=np.ones((h, w), dtype=bool),
        segmentation=None,
        intrinsics=intr,
        extrinsics=extr,
    )


class TestM14PhaseAMarkerLocalisation(unittest.TestCase):
    """Regression and sensitivity tests for M14 Phase A marker pose refinement."""

    def test_fixture_cell_preserves_3dof_baseline_and_enables_6dof_refinement(self) -> None:
        cell_3 = FixtureTaskCell(arm_type="3dof")
        cell_6 = FixtureTaskCell(arm_type="6dof")
        self.assertFalse(cell_3.localiser.refine_marker_se2)
        self.assertTrue(cell_6.localiser.refine_marker_se2)

    def test_se2_refinement_improves_orientation_across_yaws_and_noise(self) -> None:
        cell = FixtureTaskCell(arm_type="6dof")
        cell.reset_scene()
        intr = CameraIntrinsics.from_mujoco(cell.model, "overhead_rgbd_camera", 640, 480)
        extr = CameraExtrinsics.from_mujoco(cell.model, cell.data, "overhead_rgbd_camera")

        loc_base = BracketLocaliser(table_surface_z_m=0.350, refine_marker_se2=False)
        loc_ref = BracketLocaliser(table_surface_z_m=0.350, refine_marker_se2=True)

        yaws = (-110.0, -23.0, 0.0, 41.0)
        base_yaw_errs = []
        ref_clean_xy, ref_clean_yaw = [], []
        ref_noisy_xy, ref_noisy_yaw = [], []

        for idx, yaw_deg in enumerate(yaws):
            fr_clean = _render_synthetic_marker_frame(intr, extr, (0.37, 0.24), yaw_deg)
            est_b = loc_base.estimate_marker_pose(fr_clean)
            est_r = loc_ref.estimate_marker_pose(fr_clean)
            self.assertTrue(est_b.found and est_r.found)
            assert est_b.position_world_m is not None and est_b.yaw_rad is not None
            assert est_r.position_world_m is not None and est_r.yaw_rad is not None

            b_dyaw = abs(((math.degrees(est_b.yaw_rad) - yaw_deg + 180.0) % 360.0) - 180.0)
            r_dyaw = abs(((math.degrees(est_r.yaw_rad) - yaw_deg + 180.0) % 360.0) - 180.0)
            r_xy = float(np.linalg.norm(est_r.position_world_m[:2] - np.array([0.37, 0.24])) * 1000.0)
            base_yaw_errs.append(b_dyaw)
            ref_clean_xy.append(r_xy)
            ref_clean_yaw.append(r_dyaw)

            fr_noisy = _render_synthetic_marker_frame(
                intr,
                extr,
                (0.37, 0.24),
                yaw_deg,
                depth_noise_std_m=0.003,
                rgb_noise_std=8.0,
                seed=100 + idx,
            )
            est_n = loc_ref.estimate_marker_pose(fr_noisy)
            self.assertTrue(est_n.found)
            assert est_n.position_world_m is not None and est_n.yaw_rad is not None
            n_dyaw = abs(((math.degrees(est_n.yaw_rad) - yaw_deg + 180.0) % 360.0) - 180.0)
            n_xy = float(np.linalg.norm(est_n.position_world_m[:2] - np.array([0.37, 0.24])) * 1000.0)
            ref_noisy_xy.append(n_xy)
            ref_noisy_yaw.append(n_dyaw)

        self.assertLess(max(ref_clean_xy), 0.30)
        self.assertLess(max(ref_clean_yaw), 0.35)
        self.assertLess(np.mean(ref_clean_yaw), 0.35 * np.mean(base_yaw_errs))
        self.assertLess(max(ref_noisy_xy), 0.45)
        self.assertLess(max(ref_noisy_yaw), 0.45)

    def test_phase_a_benchmark_artifact_preserves_baselines_and_records_improvement(self) -> None:
        m13_path = _ROOT_DIR / "benchmarks" / "m13_fixture_results.json"
        m14_base_path = _ROOT_DIR / "benchmarks" / "m14_baseline_error_budget.json"
        pa_path = _ROOT_DIR / "benchmarks" / "m14_phase_a_results.json"
        for p in (m13_path, m14_base_path, pa_path):
            self.assertTrue(p.exists(), f"Missing artifact {p}")

        m13 = json.loads(m13_path.read_text(encoding="utf-8"))
        m14_base = json.loads(m14_base_path.read_text(encoding="utf-8"))
        pa = json.loads(pa_path.read_text(encoding="utf-8"))

        self.assertTrue(pa["preserved_3dof_baseline"])
        self.assertEqual(len(pa["trials"]), 40)

        m13_3dof = {(t["condition"], int(t["seed"])): t for t in m13["trials"] if t["arm_type"] == "3dof"}
        for t in pa["trials"]:
            if t["arm_type"] == "3dof":
                ref = m13_3dof[(t["condition"], int(t["seed"]))]
                self.assertAlmostEqual(t["final_xy_mm"], ref["placement"]["xy_error_mm"], places=3)
        pa_sum = {(s["arm_type"], s["condition"]): s for s in pa["summary"]}
        base_sum = {(s["arm_type"], s["condition"]): s for s in m14_base["summary"]}
        self.assertLess(
            pa_sum[("6dof", "aligned_yaw")]["components"]["fixture_target"]["xy_mag_mm"]["mean"],
            0.15,
        )
        self.assertEqual(pa_sum[("6dof", "aligned_yaw")]["clearance_pass_5deg"]["1.0mm"]["pass_count"], 10)
        self.assertAlmostEqual(
            pa_sum[("3dof", "aligned_yaw")]["final_xy_mm"]["mean"],
            base_sum[("3dof", "aligned_yaw")]["final_xy_mm"]["mean"],
            places=3,
        )


if __name__ == "__main__":
    unittest.main()
