"""M14 Phase 1: Non-invasive precision error-budget analysis reproducing the M13 benchmark."""

from __future__ import annotations

import csv
from dataclasses import asdict
import json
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
from evaluation import FixtureErrorBudgetInstrumentor, TrialErrorBudget, WAYPOINT_STAGES  # noqa: E402

SEEDS: tuple[int, ...] = (7, 17, 27, 37, 47, 57, 67, 77, 87, 97)
CONDITIONS: tuple[str, ...] = ("aligned_yaw", "randomised_yaw")
ARMS: tuple[str, ...] = ("3dof", "6dof")

COMPONENT_LABELS: tuple[tuple[str, str, str], ...] = (
    ("fixture_target", "comp_fixture_target_xy_mm", "comp_fixture_target_yaw_deg"),
    ("place_ik", "comp_place_ik_xy_mm", "comp_place_ik_yaw_deg"),
    ("place_ctrl", "comp_place_ctrl_xy_mm", "comp_place_ctrl_yaw_deg"),
    ("pick_and_grasp", "comp_pick_and_grasp_in_hand_xy_mm", "comp_pick_and_grasp_in_hand_yaw_deg"),
    ("in_hand_slip", "comp_in_hand_slip_xy_mm", "comp_in_hand_slip_yaw_deg"),
    ("release_settle", "comp_release_settle_shift_xy_mm", "comp_release_settle_shift_yaw_deg"),
    ("retreat_shift", "comp_retreat_shift_xy_mm", "comp_retreat_shift_yaw_deg"),
)


def _stats(vals: list[float]) -> dict[str, float] | None:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=float)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "rms": round(float(np.sqrt(np.mean(arr**2))), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _summarize_group(
    arm_type: str,
    condition: str,
    budgets: list[TrialErrorBudget],
) -> dict[str, Any]:
    executed = [b for b in budgets if b.executed and b.actual_final_xy_mm is not None]
    final_xy_norms = [float(np.linalg.norm(b.actual_final_xy_mm)) for b in executed]
    final_abs_yaws = [abs(float(b.actual_final_yaw_deg)) for b in executed if b.actual_final_yaw_deg is not None]
    closure_xy_max = max((b.closure_residual_xy_mm or 0.0 for b in executed), default=0.0)
    closure_yaw_max = max((b.closure_residual_yaw_deg or 0.0 for b in executed), default=0.0)

    components: dict[str, Any] = {}
    for label, xy_attr, yaw_attr in COMPONENT_LABELS:
        mags: list[float] = []
        projs: list[float] = []
        xs: list[float] = []
        ys: list[float] = []
        yaws: list[float] = []
        for b in executed:
            vec = np.asarray(getattr(b, xy_attr), dtype=float)
            fin = np.asarray(b.actual_final_xy_mm, dtype=float)
            fin_norm = float(np.linalg.norm(fin))
            mags.append(float(np.linalg.norm(vec)))
            xs.append(float(vec[0]))
            ys.append(float(vec[1]))
            projs.append(float(np.dot(vec, fin) / fin_norm) if fin_norm > 1e-12 else 0.0)
            yv = getattr(b, yaw_attr)
            if yv is not None:
                yaws.append(abs(float(yv)))
        components[label] = {
            "xy_mag_mm": _stats(mags),
            "signed_projection_along_final_xy_mm": _stats(projs),
            "signed_dx_mm": round(float(np.mean(xs)), 4) if xs else None,
            "signed_dy_mm": round(float(np.mean(ys)), 4) if ys else None,
            "abs_yaw_deg": _stats(yaws),
        }

    # Sub-metrics beyond telescoping vector identity
    b_perc_xy = [b.calibration_chain.bracket_perc_xy_mm for b in executed if b.calibration_chain is not None]
    b_perc_yaw = [abs(b.calibration_chain.bracket_perc_dyaw_deg) for b in executed if b.calibration_chain is not None]
    m_perc_xy = [
        b.calibration_chain.marker_perc_xy_mm
        for b in executed
        if b.calibration_chain is not None and b.calibration_chain.marker_perc_xy_mm is not None
    ]
    m_perc_yaw = [
        abs(b.calibration_chain.marker_perc_dyaw_deg)
        for b in executed
        if b.calibration_chain is not None and b.calibration_chain.marker_perc_dyaw_deg is not None
    ]
    extr_errs = [b.calibration_chain.extrinsic_tree_consistency_mm for b in executed if b.calibration_chain is not None]
    grasp_world = [b.grasp_closure_world_xy_mm for b in executed if b.grasp_closure_world_xy_mm is not None]
    grasp_yaw = [abs(b.grasp_closure_yaw_shift_deg) for b in executed if b.grasp_closure_yaw_shift_deg is not None]
    lift_slip = [b.lift_slip_local_xy_mm for b in executed if b.lift_slip_local_xy_mm is not None]
    transit_slip = [b.transit_slip_local_xy_mm for b in executed if b.transit_slip_local_xy_mm is not None]

    # Pre-release placement error before gripper opens (C4_pre_release)
    pre_release_xy = [
        float(np.linalg.norm(b.snapshots["C4_pre_release"].bracket_in_fixture_xy_mm))
        for b in executed
        if "C4_pre_release" in b.snapshots
    ]
    post_release_xy = [
        float(np.linalg.norm(b.snapshots["C5_post_release_settle"].bracket_in_fixture_xy_mm))
        for b in executed
        if "C5_post_release_settle" in b.snapshots
    ]
    rail_contact_post = sum(
        1
        for b in executed
        if "C5_post_release_settle" in b.snapshots and b.snapshots["C5_post_release_settle"].fixture_rail_contact
    )

    # Per-waypoint IK / controller telemetry
    waypoints_summary: dict[str, Any] = {}
    for stage in WAYPOINT_STAGES:
        wrecs = [w for b in executed for w in b.waypoints if w.stage == stage and w.ik_converged]
        if not wrecs:
            continue
        joint_errs = np.array([w.joint_tracking_err_rad for w in wrecs if w.joint_tracking_err_rad is not None])
        waypoints_summary[stage] = {
            "count": len(wrecs),
            "ik_xy_mm": _stats([w.ik_xy_err_mm for w in wrecs if w.ik_xy_err_mm is not None]),
            "ctrl_xy_mm": _stats([w.ctrl_xy_err_mm for w in wrecs if w.ctrl_xy_err_mm is not None]),
            "ctrl_abs_dz_mm": _stats([abs(w.ctrl_dz_mm) for w in wrecs if w.ctrl_dz_mm is not None]),
            "ctrl_abs_dyaw_deg": _stats([abs(w.ctrl_dyaw_deg) for w in wrecs if w.ctrl_dyaw_deg is not None]),
            "achieved_tilt_deg": _stats([w.achieved_tilt_deg for w in wrecs if w.achieved_tilt_deg is not None]),
            "max_joint_err_rad": _stats([w.max_joint_err_rad for w in wrecs if w.max_joint_err_rad is not None]),
            "mean_signed_joint_err_rad": [round(float(v), 6) for v in np.mean(joint_errs, axis=0)]
            if joint_errs.size > 0
            else None,
            "settled_within_tol_count": sum(1 for w in wrecs if w.settled_within_tol),
        }

    return {
        "arm_type": arm_type,
        "condition": condition,
        "n_trials": len(budgets),
        "executed_count": len(executed),
        "closure_residual_max_xy_mm": float(closure_xy_max),
        "closure_residual_max_yaw_deg": float(closure_yaw_max),
        "final_xy_mm": _stats(final_xy_norms),
        "final_abs_yaw_deg": _stats(final_abs_yaws),
        "pre_release_xy_mm": _stats(pre_release_xy),
        "post_release_settle_xy_mm": _stats(post_release_xy),
        "rail_contact_post_release_count": rail_contact_post,
        "sub_metrics": {
            "extrinsic_tree_consistency_mm": round(float(np.max(extr_errs)), 6) if extr_errs else None,
            "bracket_perception_xy_mm": _stats(b_perc_xy),
            "bracket_perception_abs_yaw_deg": _stats(b_perc_yaw),
            "marker_perception_xy_mm": _stats(m_perc_xy),
            "marker_perception_abs_yaw_deg": _stats(m_perc_yaw),
            "grasp_closure_world_xy_mm": _stats(grasp_world),
            "grasp_closure_abs_yaw_deg": _stats(grasp_yaw),
            "lift_slip_local_xy_mm": _stats(lift_slip),
            "transit_slip_local_xy_mm": _stats(transit_slip),
        },
        "components": components,
        "waypoints": waypoints_summary,
    }


def _plot_dashboard(
    summaries: list[dict[str, Any]],
    budgets_by_key: dict[tuple[str, str], list[TrialErrorBudget]],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=160)
    summary_map = {(s["arm_type"], s["condition"]): s for s in summaries}

    # Panel A: 6-DOF Component Magnitude & Signed Final Projection
    ax = axes[0]
    labels = [
        "Fixture\nTarget",
        "Place\nIK",
        "Place\nCtrl",
        "Pick+Grasp\nIn-Hand",
        "In-Hand\nSlip",
        "Release\n+Drop",
        "Retreat\nShift",
    ]
    keys = [c[0] for c in COMPONENT_LABELS]
    x = np.arange(len(keys))
    w = 0.20
    s6_al = summary_map[("6dof", "aligned_yaw")]
    s6_rn = summary_map[("6dof", "randomised_yaw")]
    vals_al_mag = [s6_al["components"][k]["xy_mag_mm"]["mean"] for k in keys]
    vals_rn_mag = [s6_rn["components"][k]["xy_mag_mm"]["mean"] for k in keys]
    vals_al_prj = [s6_al["components"][k]["signed_projection_along_final_xy_mm"]["mean"] for k in keys]
    vals_rn_prj = [s6_rn["components"][k]["signed_projection_along_final_xy_mm"]["mean"] for k in keys]

    ax.bar(x - 1.5 * w, vals_al_mag, w, label="6-DOF aligned (|e| mean)", color="#1b9e77", alpha=0.88)
    ax.bar(x - 0.5 * w, vals_al_prj, w, label="6-DOF aligned (proj)", color="#66c2a5", hatch="//")
    ax.bar(x + 0.5 * w, vals_rn_mag, w, label="6-DOF rand (|e| mean)", color="#7570b3", alpha=0.88)
    ax.bar(x + 1.5 * w, vals_rn_prj, w, label="6-DOF rand (proj)", color="#bebada", hatch="//")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("XY Error Contribution (mm)")
    ax.set_title("A. M13 6-DOF Decomposed XY Error Budget")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel B: Pre-release -> Post-release -> Final XY Progression
    ax2 = axes[1]
    stage_x = np.arange(3)
    stage_labels = ["Pre-Release\n(in hand at Place)", "Post-Release\n& Drop Settle", "Final After\nRetreat"]
    configs = [
        ("6dof", "aligned_yaw", "6-DOF aligned", "#1b9e77", "-s"),
        ("6dof", "randomised_yaw", "6-DOF randomised", "#7570b3", "-D"),
        ("3dof", "aligned_yaw", "3-DOF aligned", "#d95f02", "--o"),
        ("3dof", "randomised_yaw", "3-DOF randomised", "#e7298a", "--^"),
    ]
    for arm, cond, lbl, col, fmt in configs:
        s = summary_map[(arm, cond)]
        means = [
            s["pre_release_xy_mm"]["mean"],
            s["post_release_settle_xy_mm"]["mean"],
            s["final_xy_mm"]["mean"],
        ]
        stds = [
            s["pre_release_xy_mm"]["std"],
            s["post_release_settle_xy_mm"]["std"],
            s["final_xy_mm"]["std"],
        ]
        ax2.errorbar(stage_x, means, yerr=stds, fmt=fmt, color=col, capsize=3, linewidth=1.8, label=lbl)
    ax2.axhline(1.0, color="red", linestyle=":", linewidth=1.1, label="1.0 mm M14 target")
    ax2.set_xticks(stage_x)
    ax2.set_xticklabels(stage_labels, fontsize=8.5)
    ax2.set_ylabel("Mean Fixture XY Error (mm +/- std)")
    ax2.set_title("B. XY Error Growth Through Placement Stages")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.5, loc="upper left")

    # Panel C: Per-Joint Mean Signed Tracking Error at PLACE_DESCEND (6-DOF)
    ax3 = axes[2]
    joint_names = ["J0\nyaw", "J1\nshldr", "J2\nelbow", "J3\nw_roll", "J4\nw_pitch", "J5\nw_yaw"]
    jx = np.arange(len(joint_names))
    j_al = np.array(s6_al["waypoints"]["PLACE_DESCEND"]["mean_signed_joint_err_rad"]) * 1000.0
    j_rn = np.array(s6_rn["waypoints"]["PLACE_DESCEND"]["mean_signed_joint_err_rad"]) * 1000.0
    ax3.bar(jx - 0.18, j_al, 0.35, label="6-DOF aligned", color="#1b9e77", alpha=0.88)
    ax3.bar(jx + 0.18, j_rn, 0.35, label="6-DOF randomised", color="#7570b3", alpha=0.88)
    ax3.axhline(5.0, color="red", linestyle=":", linewidth=1.0, label="controller tol (+/-5 mrad)")
    ax3.axhline(-5.0, color="red", linestyle=":", linewidth=1.0)
    ax3.axhline(0.0, color="black", linewidth=0.8)
    ax3.set_xticks(jx)
    ax3.set_xticklabels(joint_names, fontsize=8)
    ax3.set_ylabel("Mean Joint Error (mrad = q_target - q_actual)")
    ax3.set_title("C. 6-DOF PLACE_DESCEND Steady-State Joint Error")
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.legend(fontsize=7.5, loc="lower right")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    benchmarks_dir = _ROOT_DIR / "benchmarks"
    ref_path = benchmarks_dir / "m13_fixture_results.json"
    ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
    ref_lookup = {
        (t["arm_type"], t["condition"], int(t["seed"])): t
        for t in ref_data["trials"]
    }

    trial_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    budgets_by_key: dict[tuple[str, str], list[TrialErrorBudget]] = {}

    for arm_type in ARMS:
        cell = FixtureTaskCell(arm_type=arm_type)
        instrumentor = FixtureErrorBudgetInstrumentor(cell)
        for condition in CONDITIONS:
            group_budgets: list[TrialErrorBudget] = []
            for seed in SEEDS:
                xy_m, yaw_deg = sample_bracket_pose(condition, seed)
                res, budget = instrumentor.run_instrumented_trial(
                    bracket_xy_m=xy_m,
                    bracket_yaw_deg=yaw_deg,
                    fixture_yaw_deg=0.0,
                    condition=condition,
                    seed=seed,
                )
                ref = ref_lookup[(arm_type, condition, seed)]
                assert res.placement is not None and ref["placement"] is not None
                d_xy = abs(res.placement.xy_error_mm - ref["placement"]["xy_error_mm"])
                d_yaw = abs(res.placement.signed_yaw_error_deg - ref["placement"]["signed_yaw_error_deg"])
                if d_xy > 1e-3 or d_yaw > 1e-3:
                    raise AssertionError(
                        f"M13 reproduction mismatch for ({arm_type}, {condition}, {seed}): "
                        f"d_xy={d_xy:.6f} mm, d_yaw={d_yaw:.6f} deg"
                    )
                if (budget.closure_residual_xy_mm or 0.0) > 1e-6 or (budget.closure_residual_yaw_deg or 0.0) > 1e-6:
                    raise AssertionError(
                        f"Error budget closure residual too large: "
                        f"xy={budget.closure_residual_xy_mm}, yaw={budget.closure_residual_yaw_deg}"
                    )
                group_budgets.append(budget)
                trial_rows.append(
                    {
                        "arm_type": arm_type,
                        "condition": condition,
                        "seed": seed,
                        "final_xy_mm": round(res.placement.xy_error_mm, 4),
                        "final_signed_yaw_deg": round(res.placement.signed_yaw_error_deg, 4),
                        "final_z_mm": round(res.placement.z_error_mm, 4),
                        "final_tilt_deg": round(res.placement.tilt_error_deg, 4),
                        "calibration_chain": asdict(budget.calibration_chain) if budget.calibration_chain else None,
                        "waypoints": [asdict(w) for w in budget.waypoints],
                        "snapshots": {k: asdict(v) for k, v in budget.snapshots.items()},
                        "components_xy_mm": {
                            label: getattr(budget, xy_attr)
                            for label, xy_attr, _ in COMPONENT_LABELS
                        },
                        "components_yaw_deg": {
                            label: getattr(budget, yaw_attr)
                            for label, _, yaw_attr in COMPONENT_LABELS
                        },
                        "grasp_closure_world_xy_mm": budget.grasp_closure_world_xy_mm,
                        "grasp_closure_yaw_shift_deg": budget.grasp_closure_yaw_shift_deg,
                        "lift_slip_local_xy_mm": budget.lift_slip_local_xy_mm,
                        "transit_slip_local_xy_mm": budget.transit_slip_local_xy_mm,
                        "closure_residual_xy_mm": budget.closure_residual_xy_mm,
                        "closure_residual_yaw_deg": budget.closure_residual_yaw_deg,
                    }
                )
            budgets_by_key[(arm_type, condition)] = group_budgets
            summaries.append(_summarize_group(arm_type, condition, group_budgets))

    out_json = benchmarks_dir / "m14_baseline_error_budget.json"
    out_csv = benchmarks_dir / "m14_baseline_error_budget.csv"
    out_png = benchmarks_dir / "m14_baseline_error_budget.png"

    payload = {
        "milestone": "M14 Phase 1 Baseline Error Budget (M13 Unmodified)",
        "reproduced_m13_match": True,
        "seeds": list(SEEDS),
        "conditions": list(CONDITIONS),
        "arms": list(ARMS),
        "summary": summaries,
        "trials": trial_rows,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "arm_type",
                "condition",
                "component",
                "xy_mag_mean_mm",
                "xy_mag_rms_mm",
                "xy_mag_max_mm",
                "proj_along_final_mean_mm",
                "signed_dx_mean_mm",
                "signed_dy_mean_mm",
                "abs_yaw_mean_deg",
                "abs_yaw_max_deg",
            ]
        )
        for s in summaries:
            for label, _, _ in COMPONENT_LABELS:
                c = s["components"][label]
                writer.writerow(
                    [
                        s["arm_type"],
                        s["condition"],
                        label,
                        c["xy_mag_mm"]["mean"],
                        c["xy_mag_mm"]["rms"],
                        c["xy_mag_mm"]["max"],
                        c["signed_projection_along_final_xy_mm"]["mean"],
                        c["signed_dx_mm"],
                        c["signed_dy_mm"],
                        c["abs_yaw_deg"]["mean"],
                        c["abs_yaw_deg"]["max"],
                    ]
                )
            writer.writerow(
                [
                    s["arm_type"],
                    s["condition"],
                    "TOTAL_FINAL",
                    s["final_xy_mm"]["mean"],
                    s["final_xy_mm"]["rms"],
                    s["final_xy_mm"]["max"],
                    s["final_xy_mm"]["mean"],
                    "",
                    "",
                    s["final_abs_yaw_deg"]["mean"],
                    s["final_abs_yaw_deg"]["max"],
                ]
            )

    _plot_dashboard(summaries, budgets_by_key, out_png)

    print("\n=== M14 PHASE 1: M13 BASELINE ERROR BUDGET SUMMARY ===")
    for s in summaries:
        print(
            f"\n[{s['arm_type']} | {s['condition']}] Final XY mean={s['final_xy_mm']['mean']:.3f} mm "
            f"(max={s['final_xy_mm']['max']:.3f} mm), Yaw mean={s['final_abs_yaw_deg']['mean']:.3f} deg | "
            f"PreRel={s['pre_release_xy_mm']['mean']:.3f} mm -> PostRel={s['post_release_settle_xy_mm']['mean']:.3f} mm | "
            f"RailContact={s['rail_contact_post_release_count']}/10 | "
            f"ClosureMax=({s['closure_residual_max_xy_mm']:.2e} mm, {s['closure_residual_max_yaw_deg']:.2e} deg)"
        )
        for label, _, _ in COMPONENT_LABELS:
            c = s["components"][label]
            print(
                f"  {label:16s}: |e|={c['xy_mag_mm']['mean']:6.3f} mm "
                f"(rms={c['xy_mag_mm']['rms']:6.3f}, max={c['xy_mag_mm']['max']:6.3f}) "
                f"| proj={c['signed_projection_along_final_xy_mm']['mean']:+6.3f} mm "
                f"| yaw={c['abs_yaw_deg']['mean']:6.3f} deg"
            )
    print(f"\nSaved: {out_json}\nSaved: {out_csv}\nSaved: {out_png}")


if __name__ == "__main__":
    main()
