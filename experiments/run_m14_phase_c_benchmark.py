"""M14 Phase C: Integrated grasp stability, SE(2) bracket refinement, and full 40-trial benchmark."""

from __future__ import annotations

import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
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
from tools.wilson_ci import wilson_ci  # noqa: E402
from experiments.run_m14_error_budget import (  # noqa: E402
    ARMS,
    COMPONENT_LABELS,
    CONDITIONS,
    SEEDS,
    _summarize_group,
)

CLEARANCES_MM: tuple[str, ...] = ("5.0mm", "2.0mm", "1.0mm", "0.5mm")


def _plot_phase_c(
    base_budget: dict[str, Any],
    pa_results: dict[str, Any],
    pb_results: dict[str, Any],
    pc_summaries: list[dict[str, Any]],
    out_png: Path,
) -> None:
    base_map = {(s["arm_type"], s["condition"]): s for s in base_budget["summary"]}
    pa_map = {(s["arm_type"], s["condition"]): s for s in pa_results["summary"]}
    pb_map = {(s["arm_type"], s["condition"]): s for s in pb_results["summary"]}
    pc_map = {(s["arm_type"], s["condition"]): s for s in pc_summaries}

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # Panel A: 6-DOF Full Error-Budget Waterfall Progression (M13 -> Phase A -> Phase B -> Phase C)
    ax = axes[0]
    cats = ["Aligned\nFinal XY", "Random\nFinal XY", "Aligned\nPick+Grasp", "Random\nSlip"]
    v_m13 = [
        base_map[("6dof", "aligned_yaw")]["final_xy_mm"]["mean"],
        base_map[("6dof", "randomised_yaw")]["final_xy_mm"]["mean"],
        base_map[("6dof", "aligned_yaw")]["components"]["pick_and_grasp"]["xy_mag_mm"]["mean"],
        base_map[("6dof", "randomised_yaw")]["components"]["in_hand_slip"]["xy_mag_mm"]["mean"],
    ]
    v_pa = [
        pa_map[("6dof", "aligned_yaw")]["final_xy_mm"]["mean"],
        pa_map[("6dof", "randomised_yaw")]["final_xy_mm"]["mean"],
        pa_map[("6dof", "aligned_yaw")]["components"]["pick_and_grasp"]["xy_mag_mm"]["mean"],
        pa_map[("6dof", "randomised_yaw")]["components"]["in_hand_slip"]["xy_mag_mm"]["mean"],
    ]
    v_pb = [
        pb_map[("6dof", "aligned_yaw")]["final_xy_mm"]["mean"],
        pb_map[("6dof", "randomised_yaw")]["final_xy_mm"]["mean"],
        pb_map[("6dof", "aligned_yaw")]["components"]["pick_and_grasp"]["xy_mag_mm"]["mean"],
        pb_map[("6dof", "randomised_yaw")]["components"]["in_hand_slip"]["xy_mag_mm"]["mean"],
    ]
    v_pc = [
        pc_map[("6dof", "aligned_yaw")]["final_xy_mm"]["mean"],
        pc_map[("6dof", "randomised_yaw")]["final_xy_mm"]["mean"],
        pc_map[("6dof", "aligned_yaw")]["components"]["pick_and_grasp"]["xy_mag_mm"]["mean"],
        pc_map[("6dof", "randomised_yaw")]["components"]["in_hand_slip"]["xy_mag_mm"]["mean"],
    ]
    x = np.arange(len(cats))
    w = 0.20
    bars = [
        ax.bar(x - 1.5 * w, v_m13, w, label="M13 Baseline", color="#d95f02", alpha=0.88),
        ax.bar(x - 0.5 * w, v_pa, w, label="Phase A (Marker SE2)", color="#7570b3", alpha=0.88),
        ax.bar(x + 0.5 * w, v_pb, w, label="Phase B (+Ctrl Trim)", color="#66a61e", alpha=0.88),
        ax.bar(x + 1.5 * w, v_pc, w, label="Phase C (+Grasp/Bracket SE2)", color="#1b9e77", alpha=0.95),
    ]
    for grp in bars:
        for b in grp:
            h = b.get_height()
            ax.annotate(f"{h:.2f}", (b.get_x() + b.get_width() / 2, h), (0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=6.8)
    ax.axhline(1.0, color="red", linestyle=":", linewidth=1.0, label="1.0 mm M14 target")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("Mean XY Error (mm)")
    ax.set_title("A. M14 Full 6-DOF Precision Progression")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.0, loc="upper right")

    # Panel B: Randomised-Yaw Dominant Component Breakdown (M13 -> Phase C)
    ax2 = axes[1]
    comp_keys = [
        ("fixture_target", "Fixture\nTarget"),
        ("pick_and_grasp", "Pick &\nGrasp"),
        ("in_hand_slip", "In-Hand\nSlip"),
        ("place_ctrl", "Place\nCtrl"),
        ("release_settle", "Release\nSettle"),
    ]
    xc2 = np.arange(len(comp_keys))
    c_m13 = [base_map[("6dof", "randomised_yaw")]["components"][k]["xy_mag_mm"]["mean"] for k, _ in comp_keys]
    c_pb = [pb_map[("6dof", "randomised_yaw")]["components"][k]["xy_mag_mm"]["mean"] for k, _ in comp_keys]
    c_pc = [pc_map[("6dof", "randomised_yaw")]["components"][k]["xy_mag_mm"]["mean"] for k, _ in comp_keys]
    ax2.bar(xc2 - 0.26, c_m13, 0.25, label="M13 Baseline", color="#d95f02", alpha=0.88)
    ax2.bar(xc2, c_pb, 0.25, label="M14 Phase B", color="#66a61e", alpha=0.88)
    ax2.bar(xc2 + 0.26, c_pc, 0.25, label="M14 Phase C", color="#1b9e77", alpha=0.95)
    ax2.set_xticks(xc2)
    ax2.set_xticklabels([lbl for _, lbl in comp_keys], fontsize=8)
    ax2.set_ylabel("Component Mean XY (mm)")
    ax2.set_title("B. Randomised-Yaw Component Attribution")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.5)

    # Panel C: Clearance Pass Rates Across 3-DOF Baseline and 6-DOF Milestones
    ax3 = axes[2]
    xc = np.arange(len(CLEARANCES_MM))
    series = (
        (pc_map[("3dof", "randomised_yaw")]["clearance_pass_5deg"], "3-DOF random (hist.)", "#999999"),
        (pb_map[("6dof", "randomised_yaw")]["clearance_pass_5deg"], "6-DOF Phase B random", "#a6dba0"),
        (pc_map[("6dof", "aligned_yaw")]["clearance_pass_5deg"], "6-DOF Phase C aligned", "#1b7837"),
        (pc_map[("6dof", "randomised_yaw")]["clearance_pass_5deg"], "6-DOF Phase C random", "#762a83"),
    )
    for idx, (src, lbl, col) in enumerate(series):
        vals = [src[c]["pass_rate_pct"] for c in CLEARANCES_MM]
        ax3.bar(xc + (idx - 1.5) * 0.20, vals, 0.20, label=lbl, color=col, edgecolor="black", linewidth=0.5)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(CLEARANCES_MM)
    ax3.set_ylim(0, 114)
    ax3.set_ylabel("Pass Rate % (+/-5 deg yaw)")
    ax3.set_title("C. Fixture Clearance Pass Rates (Phase C)")
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.legend(fontsize=7.2, loc="upper right")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    benchmarks_dir = _ROOT_DIR / "benchmarks"
    m13_ref = json.loads((benchmarks_dir / "m13_fixture_results.json").read_text(encoding="utf-8"))
    base_budget = json.loads((benchmarks_dir / "m14_baseline_error_budget.json").read_text(encoding="utf-8"))
    pa_results = json.loads((benchmarks_dir / "m14_phase_a_results.json").read_text(encoding="utf-8"))
    pb_results = json.loads((benchmarks_dir / "m14_phase_b_results.json").read_text(encoding="utf-8"))
    m13_trial_map = {(t["arm_type"], t["condition"], int(t["seed"])): t for t in m13_ref["trials"]}

    pc_trials: list[dict[str, Any]] = []
    pc_summaries: list[dict[str, Any]] = []

    for arm_type in ARMS:
        cell = FixtureTaskCell(arm_type=arm_type)
        instrumentor = FixtureErrorBudgetInstrumentor(cell)
        for condition in CONDITIONS:
            group_budgets: list[TrialErrorBudget] = []
            pass_5deg: dict[str, int] = {c: 0 for c in CLEARANCES_MM}
            pass_2deg: dict[str, int] = {c: 0 for c in CLEARANCES_MM}
            elapsed_steps_list: list[int] = []
            wall_times: list[float] = []

            for seed in SEEDS:
                xy_m, yaw_deg = sample_bracket_pose(condition, seed)
                t0 = time.perf_counter()
                res, budget = instrumentor.run_instrumented_trial(
                    bracket_xy_m=xy_m,
                    bracket_yaw_deg=yaw_deg,
                    fixture_yaw_deg=0.0,
                    condition=condition,
                    seed=seed,
                )
                wall_times.append(time.perf_counter() - t0)
                assert res.executed and res.placement is not None
                elapsed_steps_list.append(int(res.elapsed_steps))

                if arm_type == "3dof":
                    ref3 = m13_trial_map[("3dof", condition, seed)]
                    if (
                        abs(res.placement.xy_error_mm - ref3["placement"]["xy_error_mm"]) > 1e-3
                        or abs(res.placement.signed_yaw_error_deg - ref3["placement"]["signed_yaw_error_deg"]) > 1e-3
                    ):
                        raise AssertionError(f"3-DOF baseline altered in ({condition}, {seed})")
                if (budget.closure_residual_xy_mm or 0.0) > 1e-6 or (budget.closure_residual_yaw_deg or 0.0) > 1e-6:
                    raise AssertionError("Phase C closure residual exceeded 1e-6")

                for c_key in CLEARANCES_MM:
                    if res.placement.clearance_pass[c_key]:
                        pass_5deg[c_key] += 1
                    if res.placement.tight_yaw_clearance_pass[c_key]:
                        pass_2deg[c_key] += 1

                group_budgets.append(budget)
                pc_trials.append(
                    {
                        "arm_type": arm_type,
                        "condition": condition,
                        "seed": seed,
                        "elapsed_steps": res.elapsed_steps,
                        "final_xy_mm": round(res.placement.xy_error_mm, 4),
                        "final_signed_yaw_deg": round(res.placement.signed_yaw_error_deg, 4),
                        "final_z_mm": round(res.placement.z_error_mm, 4),
                        "final_tilt_deg": round(res.placement.tilt_error_deg, 4),
                        "clearance_pass_5deg": res.placement.clearance_pass,
                        "clearance_pass_2deg": res.placement.tight_yaw_clearance_pass,
                        "waypoints": [asdict(w) for w in budget.waypoints],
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
            summary["mean_elapsed_steps"] = round(float(np.mean(elapsed_steps_list)), 1)
            summary["mean_trial_wall_s"] = round(float(np.mean(wall_times)), 3)
            pc_summaries.append(summary)

    out_json = benchmarks_dir / "m14_phase_c_results.json"
    out_csv = benchmarks_dir / "m14_phase_c_summary.csv"
    out_png = benchmarks_dir / "m14_phase_c_comparison.png"

    payload = {
        "milestone": "M14 Phase C — Integrated Grasp Stability & Bracket SE(2) Precision",
        "preserved_3dof_baseline": True,
        "phase_c_parameters": {
            "refine_bracket_se2": True,
            "max_loaded_joint_speed_rad_s": 0.65,
            "close_duration_s": 0.35,
            "lift_duration_s": 0.75,
            "place_clearance_m": 0.0005,
        },
        "seeds": list(SEEDS),
        "conditions": list(CONDITIONS),
        "arms": list(ARMS),
        "summary": pc_summaries,
        "trials": pc_trials,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "arm_type",
                "condition",
                "in_hand_slip_mean_mm",
                "pick_and_grasp_mean_mm",
                "place_ctrl_mean_mm",
                "release_settle_mean_mm",
                "final_xy_mean_mm",
                "final_xy_max_mm",
                "final_abs_yaw_mean_deg",
                "mean_elapsed_steps",
                "pass_5.0mm",
                "pass_2.0mm",
                "pass_1.0mm",
                "ci95_1.0mm",
                "pass_0.5mm",
                "ci95_0.5mm",
            ]
        )
        for s in pc_summaries:
            writer.writerow(
                [
                    s["arm_type"],
                    s["condition"],
                    s["components"]["in_hand_slip"]["xy_mag_mm"]["mean"],
                    s["components"]["pick_and_grasp"]["xy_mag_mm"]["mean"],
                    s["components"]["place_ctrl"]["xy_mag_mm"]["mean"],
                    s["components"]["release_settle"]["xy_mag_mm"]["mean"],
                    s["final_xy_mm"]["mean"],
                    s["final_xy_mm"]["max"],
                    s["final_abs_yaw_deg"]["mean"],
                    s["mean_elapsed_steps"],
                    f"{s['clearance_pass_5deg']['5.0mm']['pass_count']}/{s['clearance_pass_5deg']['5.0mm']['total']}",
                    f"{s['clearance_pass_5deg']['2.0mm']['pass_count']}/{s['clearance_pass_5deg']['2.0mm']['total']}",
                    f"{s['clearance_pass_5deg']['1.0mm']['pass_count']}/{s['clearance_pass_5deg']['1.0mm']['total']}",
                    s["clearance_pass_5deg"]["1.0mm"]["wilson_95_ci_pct"],
                    f"{s['clearance_pass_5deg']['0.5mm']['pass_count']}/{s['clearance_pass_5deg']['0.5mm']['total']}",
                    s["clearance_pass_5deg"]["0.5mm"]["wilson_95_ci_pct"],
                ]
            )

    _plot_phase_c(base_budget, pa_results, pb_results, pc_summaries, out_png)

    for s in pc_summaries:
        print(
            f"[{s['arm_type']:4s} | {s['condition']:14s}] "
            f"Final={s['final_xy_mm']['mean']:.3f}mm (max={s['final_xy_mm']['max']:.3f}) "
            f"Yaw={s['final_abs_yaw_deg']['mean']:.3f}d | "
            f"Slip={s['components']['in_hand_slip']['xy_mag_mm']['mean']:.3f}mm "
            f"P+G={s['components']['pick_and_grasp']['xy_mag_mm']['mean']:.3f}mm "
            f"Rel={s['components']['release_settle']['xy_mag_mm']['mean']:.3f}mm | "
            f"1.0mm={s['clearance_pass_5deg']['1.0mm']['pass_count']}/10 "
            f"0.5mm={s['clearance_pass_5deg']['0.5mm']['pass_count']}/10"
        )


if __name__ == "__main__":
    main()
