"""M14 Phase A Benchmark: Improved fixture reference-marker estimation (independent of Phase B/C)."""

from __future__ import annotations

import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _ROOT_DIR / "src"
for _p in (_SRC_DIR, _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from application import FixtureTaskCell, sample_bracket_pose  # noqa: E402
from evaluation import FixtureErrorBudgetInstrumentor, TrialErrorBudget  # noqa: E402
from experiments.run_m14_error_budget import (  # noqa: E402
    ARMS,
    COMPONENT_LABELS,
    CONDITIONS,
    SEEDS,
    _stats,
    _summarize_group,
)
from perception import (  # noqa: E402
    BracketLocaliser,
    CameraConfig,
    InspectionFrameTree,
    RGBDCamera,
    TransformSE3,
    yaw_to_rotation_matrix,
)
from tools.wilson_ci import wilson_ci  # noqa: E402

CLEARANCES_MM: tuple[str, ...] = ("5.0mm", "2.0mm", "1.0mm", "0.5mm")
YAW_SWEEP_DEG: tuple[float, ...] = (-135.0, -47.0, 0.0, 23.0, 115.0)


def _evaluate_marker_sensitivity(cell: FixtureTaskCell) -> list[dict[str, Any]]:
    """Measure marker & 110 mm lever-arm fixture error across yaws, resolutions, and noise."""
    rows: list[dict[str, Any]] = []
    base_loc = BracketLocaliser(
        table_surface_z_m=float(cell.pp_cfg["table_surface_z_m"]),
        bracket_half_height_m=float(cell.bracket_cfg["half_height_m"]),
        key_center_bias_m=0.004,
        refine_marker_se2=False,
    )
    ref_loc = BracketLocaliser(
        table_surface_z_m=float(cell.pp_cfg["table_surface_z_m"]),
        bracket_half_height_m=float(cell.bracket_cfg["half_height_m"]),
        key_center_bias_m=0.004,
        refine_marker_se2=True,
    )

    for w, h in ((640, 480), (1280, 960)):
        cam_cfg = CameraConfig(**{**cell.camera.config.__dict__, "width": w, "height": h})
        cam = RGBDCamera(cell.model, cam_cfg)
        for noisy, noise_label in ((False, "clean"), (True, "depth_3mm_rgb_8")):
            rng = np.random.default_rng(42)
            for method, loc in (("baseline", base_loc), ("phase_a_se2", ref_loc)):
                m_xy, m_yaw, fix_xy = [], [], []
                for fyaw in YAW_SWEEP_DEG:
                    cell.reset_scene(fixture_yaw_deg=fyaw)
                    cell.controller.set_configuration_rad(cell._observe_q)
                    fr = cam.capture_rgbd(cell.data, include_segmentation=False)
                    if noisy:
                        rgb_n = np.clip(
                            fr.rgb.astype(float) + rng.normal(0.0, 8.0, fr.rgb.shape), 0.0, 255.0
                        ).astype(np.uint8)
                        dep_n = fr.depth_m + rng.normal(0.0, 0.003, fr.depth_m.shape).astype(np.float32)
                        fr = type(fr)(
                            rgb=rgb_n,
                            depth_m=dep_n,
                            valid_mask=fr.valid_mask,
                            segmentation=None,
                            intrinsics=fr.intrinsics,
                            extrinsics=fr.extrinsics,
                        )
                    tree = InspectionFrameTree.from_mujoco(
                        cell.model,
                        cell.data,
                        fixture_body=str(cell.fixture_cfg["body_name"]),
                        marker_body=str(cell.fixture_cfg["marker_body_name"]),
                        component_body=str(cell.bracket_cfg["body_name"]),
                    )
                    T_w_m_true = tree.T_world_base @ tree.T_base_marker
                    est = loc.estimate_marker_pose(fr)
                    assert est.found and est.position_world_m is not None and est.yaw_rad is not None
                    assert est.T_camera_marker is not None
                    m_xy.append(float(np.linalg.norm(est.position_world_m[:2] - T_w_m_true.translation_m[:2]) * 1000.0))
                    dyaw = ((math.degrees(est.yaw_rad - T_w_m_true.yaw_rad) + 180.0) % 360.0) - 180.0
                    m_yaw.append(abs(dyaw))
                    T_w_f_est = tree.T_world_base @ tree.fixture_from_camera_marker(est.T_camera_marker)
                    fix_xy.append(
                        float(np.linalg.norm(T_w_f_est.translation_m[:2] - tree.T_world_fixture.translation_m[:2]) * 1000.0)
                    )
                rows.append(
                    {
                        "resolution": f"{w}x{h}",
                        "noise": noise_label,
                        "method": method,
                        "n_yaws": len(YAW_SWEEP_DEG),
                        "marker_xy_mm": _stats(m_xy),
                        "marker_abs_yaw_deg": _stats(m_yaw),
                        "fixture_target_xy_mm": _stats(fix_xy),
                    }
                )
    return rows


def _plot_phase_a_comparison(
    base_summaries: list[dict[str, Any]],
    phase_a_summaries: list[dict[str, Any]],
    clearance_rows: list[dict[str, Any]],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)
    b_map = {(s["arm_type"], s["condition"]): s for s in base_summaries}
    a_map = {(s["arm_type"], s["condition"]): s for s in phase_a_summaries}

    # Panel A: 6-DOF Fixture Target vs Total Placement Error (Baseline vs Phase A)
    ax = axes[0]
    cats = ["aligned\nFixTgt", "aligned\nFinalXY", "randomised\nFixTgt", "randomised\nFinalXY"]
    base_vals = [
        b_map[("6dof", "aligned_yaw")]["components"]["fixture_target"]["xy_mag_mm"]["mean"],
        b_map[("6dof", "aligned_yaw")]["final_xy_mm"]["mean"],
        b_map[("6dof", "randomised_yaw")]["components"]["fixture_target"]["xy_mag_mm"]["mean"],
        b_map[("6dof", "randomised_yaw")]["final_xy_mm"]["mean"],
    ]
    a_vals = [
        a_map[("6dof", "aligned_yaw")]["components"]["fixture_target"]["xy_mag_mm"]["mean"],
        a_map[("6dof", "aligned_yaw")]["final_xy_mm"]["mean"],
        a_map[("6dof", "randomised_yaw")]["components"]["fixture_target"]["xy_mag_mm"]["mean"],
        a_map[("6dof", "randomised_yaw")]["final_xy_mm"]["mean"],
    ]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, base_vals, w, label="M13 / Phase 1 Baseline", color="#d95f02", alpha=0.85)
    b2 = ax.bar(x + w / 2, a_vals, w, label="M14 Phase A (SE2 Marker)", color="#1b9e77", alpha=0.90)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h), (0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    ax.axhline(1.0, color="red", linestyle=":", linewidth=1.0, label="1.0 mm benchmark")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("Mean XY Error (mm)")
    ax.set_title("A. 6-DOF Fixture Target & Final XY Error")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.5)

    # Panel B: Remaining 6-DOF Phase A Components (showing Phase B/C targets)
    ax2 = axes[1]
    keys = [c[0] for c in COMPONENT_LABELS]
    lbls = ["FixTgt", "PlaceIK", "PlaceCtrl", "Pick+Grp", "Slip", "Rel+Drop", "Retreat"]
    xk = np.arange(len(keys))
    al_m = [a_map[("6dof", "aligned_yaw")]["components"][k]["xy_mag_mm"]["mean"] for k in keys]
    rn_m = [a_map[("6dof", "randomised_yaw")]["components"][k]["xy_mag_mm"]["mean"] for k in keys]
    ax2.bar(xk - 0.18, al_m, 0.35, label="6-DOF aligned (Phase A)", color="#1b9e77", alpha=0.9)
    ax2.bar(xk + 0.18, rn_m, 0.35, label="6-DOF randomised (Phase A)", color="#7570b3", alpha=0.9)
    ax2.set_xticks(xk)
    ax2.set_xticklabels(lbls, fontsize=8, rotation=20)
    ax2.set_ylabel("Mean |e| Contribution (mm)")
    ax2.set_title("B. Remaining 6-DOF Components After Phase A")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.5)

    # Panel C: Clearance Pass Rates for 6-DOF Phase A vs M13 Baseline
    ax3 = axes[2]
    clr_map = {(r["arm_type"], r["condition"]): r for r in clearance_rows}
    xc = np.arange(len(CLEARANCES_MM))
    m13_al = clr_map[("6dof_m13_ref", "aligned_yaw")]
    pa_al = clr_map[("6dof", "aligned_yaw")]
    m13_rn = clr_map[("6dof_m13_ref", "randomised_yaw")]
    pa_rn = clr_map[("6dof", "randomised_yaw")]
    series = [
        (m13_al, "M13 6-DOF aligned", "#d95f02", 0.55),
        (pa_al, "Phase A 6-DOF aligned", "#1b9e77", 0.90),
        (m13_rn, "M13 6-DOF randomised", "#e7298a", 0.55),
        (pa_rn, "Phase A 6-DOF randomised", "#7570b3", 0.90),
    ]
    bw = 0.20
    for idx, (row, lbl, col, alp) in enumerate(series):
        vals = [row["clearance_pass_5deg"][c]["pass_rate_pct"] for c in CLEARANCES_MM]
        ax3.bar(xc + (idx - 1.5) * bw, vals, bw, label=lbl, color=col, alpha=alp, edgecolor="black", linewidth=0.5)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(CLEARANCES_MM)
    ax3.set_ylim(0, 112)
    ax3.set_ylabel("Pass Rate % (+/-5 deg yaw)")
    ax3.set_title("C. Fixture Clearance Pass Rates (Phase A)")
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.legend(fontsize=7.5, loc="upper right")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    benchmarks_dir = _ROOT_DIR / "benchmarks"
    m13_ref = json.loads((benchmarks_dir / "m13_fixture_results.json").read_text(encoding="utf-8"))
    base_budget = json.loads((benchmarks_dir / "m14_baseline_error_budget.json").read_text(encoding="utf-8"))
    m13_trial_map = {(t["arm_type"], t["condition"], int(t["seed"])): t for t in m13_ref["trials"]}

    cell_6 = FixtureTaskCell(arm_type="6dof")
    sensitivity_rows = _evaluate_marker_sensitivity(cell_6)

    phase_a_trials: list[dict[str, Any]] = []
    phase_a_summaries: list[dict[str, Any]] = []
    clearance_rows: list[dict[str, Any]] = []

    for arm_type in ARMS:
        cell = cell_6 if arm_type == "6dof" else FixtureTaskCell(arm_type="3dof")
        instrumentor = FixtureErrorBudgetInstrumentor(cell)
        for condition in CONDITIONS:
            group_budgets: list[TrialErrorBudget] = []
            pass_5deg: dict[str, int] = {c: 0 for c in CLEARANCES_MM}
            pass_2deg: dict[str, int] = {c: 0 for c in CLEARANCES_MM}

            for seed in SEEDS:
                xy_m, yaw_deg = sample_bracket_pose(condition, seed)
                res, budget = instrumentor.run_instrumented_trial(
                    bracket_xy_m=xy_m,
                    bracket_yaw_deg=yaw_deg,
                    fixture_yaw_deg=0.0,
                    condition=condition,
                    seed=seed,
                )
                assert res.placement is not None
                if arm_type == "3dof":
                    ref3 = m13_trial_map[("3dof", condition, seed)]
                    if (
                        abs(res.placement.xy_error_mm - ref3["placement"]["xy_error_mm"]) > 1e-3
                        or abs(res.placement.signed_yaw_error_deg - ref3["placement"]["signed_yaw_error_deg"]) > 1e-3
                    ):
                        raise AssertionError(f"3-DOF baseline altered in ({condition}, {seed})")
                if (budget.closure_residual_xy_mm or 0.0) > 1e-6 or (budget.closure_residual_yaw_deg or 0.0) > 1e-6:
                    raise AssertionError("Phase A closure residual exceeded 1e-6")

                for c_key in CLEARANCES_MM:
                    if res.placement.clearance_pass[c_key]:
                        pass_5deg[c_key] += 1
                    if res.placement.tight_yaw_clearance_pass[c_key]:
                        pass_2deg[c_key] += 1

                group_budgets.append(budget)
                phase_a_trials.append(
                    {
                        "arm_type": arm_type,
                        "condition": condition,
                        "seed": seed,
                        "final_xy_mm": round(res.placement.xy_error_mm, 4),
                        "final_signed_yaw_deg": round(res.placement.signed_yaw_error_deg, 4),
                        "final_z_mm": round(res.placement.z_error_mm, 4),
                        "final_tilt_deg": round(res.placement.tilt_error_deg, 4),
                        "clearance_pass_5deg": res.placement.clearance_pass,
                        "clearance_pass_2deg": res.placement.tight_yaw_clearance_pass,
                        "calibration_chain": asdict(budget.calibration_chain) if budget.calibration_chain else None,
                        "components_xy_mm": {lbl: getattr(budget, xy_attr) for lbl, xy_attr, _ in COMPONENT_LABELS},
                        "components_yaw_deg": {lbl: getattr(budget, y_attr) for lbl, _, y_attr in COMPONENT_LABELS},
                    }
                )

            summary = _summarize_group(arm_type, condition, group_budgets)
            c5_dict: dict[str, Any] = {}
            c2_dict: dict[str, Any] = {}
            n = len(SEEDS)
            for c_key in CLEARANCES_MM:
                r5, lo5, hi5 = wilson_ci(pass_5deg[c_key], n)
                r2, lo2, hi2 = wilson_ci(pass_2deg[c_key], n)
                c5_dict[c_key] = {"pass_count": pass_5deg[c_key], "total": n, "pass_rate_pct": round(r5, 2), "wilson_95_ci_pct": [round(lo5, 2), round(hi5, 2)]}
                c2_dict[c_key] = {"pass_count": pass_2deg[c_key], "total": n, "pass_rate_pct": round(r2, 2), "wilson_95_ci_pct": [round(lo2, 2), round(hi2, 2)]}
            summary["clearance_pass_5deg"] = c5_dict
            summary["clearance_pass_2deg"] = c2_dict
            phase_a_summaries.append(summary)
            clearance_rows.append(
                {
                    "arm_type": arm_type,
                    "condition": condition,
                    "clearance_pass_5deg": c5_dict,
                    "clearance_pass_2deg": c2_dict,
                }
            )

    for s in m13_ref["summary"]:
        if s["arm_type"] == "6dof":
            clearance_rows.append(
                {
                    "arm_type": "6dof_m13_ref",
                    "condition": s["condition"],
                    "clearance_pass_5deg": s["clearance_pass_5deg_gate"],
                    "clearance_pass_2deg": s["clearance_pass_2deg_gate"],
                }
            )

    out_json = benchmarks_dir / "m14_phase_a_results.json"
    out_csv = benchmarks_dir / "m14_phase_a_summary.csv"
    out_png = benchmarks_dir / "m14_phase_a_comparison.png"

    payload = {
        "milestone": "M14 Phase A — Improved Fixture Reference Marker Estimation",
        "preserved_3dof_baseline": True,
        "seeds": list(SEEDS),
        "conditions": list(CONDITIONS),
        "arms": list(ARMS),
        "marker_sensitivity_suite": sensitivity_rows,
        "summary": phase_a_summaries,
        "trials": phase_a_trials,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "arm_type",
                "condition",
                "marker_xy_mm",
                "marker_abs_yaw_deg",
                "fixture_target_xy_mm",
                "final_xy_mean_mm",
                "final_xy_rms_mm",
                "final_xy_max_mm",
                "final_abs_yaw_mean_deg",
                "pass_5.0mm",
                "ci95_5.0mm",
                "pass_2.0mm",
                "ci95_2.0mm",
                "pass_1.0mm",
                "ci95_1.0mm",
                "pass_0.5mm",
                "ci95_0.5mm",
            ]
        )
        for s in phase_a_summaries:
            sm = s["sub_metrics"]
            ft = s["components"]["fixture_target"]["xy_mag_mm"]["mean"]
            c5 = s["clearance_pass_5deg"]
            writer.writerow(
                [
                    s["arm_type"],
                    s["condition"],
                    sm["marker_perception_xy_mm"]["mean"],
                    sm["marker_perception_abs_yaw_deg"]["mean"],
                    ft,
                    s["final_xy_mm"]["mean"],
                    s["final_xy_mm"]["rms"],
                    s["final_xy_mm"]["max"],
                    s["final_abs_yaw_deg"]["mean"],
                    f"{c5['5.0mm']['pass_count']}/10",
                    c5["5.0mm"]["wilson_95_ci_pct"],
                    f"{c5['2.0mm']['pass_count']}/10",
                    c5["2.0mm"]["wilson_95_ci_pct"],
                    f"{c5['1.0mm']['pass_count']}/10",
                    c5["1.0mm"]["wilson_95_ci_pct"],
                    f"{c5['0.5mm']['pass_count']}/10",
                    c5["0.5mm"]["wilson_95_ci_pct"],
                ]
            )

    _plot_phase_a_comparison(base_budget["summary"], phase_a_summaries, clearance_rows, out_png)

    print("\n=== M14 PHASE A MARKER SENSITIVITY (5 YAWS: [-135, -47, 0, 23, 115] deg) ===")
    for row in sensitivity_rows:
        print(
            f"  {row['resolution']} | {row['noise']:15s} | {row['method']:11s} -> "
            f"marker_xy={row['marker_xy_mm']['mean']:.3f}mm (max {row['marker_xy_mm']['max']:.3f}), "
            f"marker_yaw={row['marker_abs_yaw_deg']['mean']:.3f}deg (max {row['marker_abs_yaw_deg']['max']:.3f}), "
            f"fixture_tgt={row['fixture_target_xy_mm']['mean']:.3f}mm (max {row['fixture_target_xy_mm']['max']:.3f})"
        )

    print("\n=== M14 PHASE A END-TO-END FIXTURE BENCHMARK (40 TRIALS) ===")
    for s in phase_a_summaries:
        c5 = s["clearance_pass_5deg"]
        print(
            f"[{s['arm_type']} | {s['condition']}] FinalXY mean={s['final_xy_mm']['mean']:.3f} "
            f"rms={s['final_xy_mm']['rms']:.3f} max={s['final_xy_mm']['max']:.3f} mm | "
            f"FixTgt={s['components']['fixture_target']['xy_mag_mm']['mean']:.3f} mm "
            f"({s['sub_metrics']['marker_perception_abs_yaw_deg']['mean']:.3f} deg) | "
            f"Pass 5/2/1/0.5mm = {c5['5.0mm']['pass_count']}/10, {c5['2.0mm']['pass_count']}/10, "
            f"{c5['1.0mm']['pass_count']}/10, {c5['0.5mm']['pass_count']}/10"
        )
    print(f"Saved: {out_json}\nSaved: {out_csv}\nSaved: {out_png}")


if __name__ == "__main__":
    main()
