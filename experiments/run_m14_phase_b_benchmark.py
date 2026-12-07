"""M14 Phase B Benchmark: Precision controller with integral trim & Cartesian settling."""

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
from experiments.run_m14_error_budget import (  # noqa: E402
    ARMS,
    COMPONENT_LABELS,
    CONDITIONS,
    SEEDS,
    _summarize_group,
)
from manipulation import ControllerConfig  # noqa: E402
from tools.wilson_ci import wilson_ci  # noqa: E402

CLEARANCES_MM: tuple[str, ...] = ("5.0mm", "2.0mm", "1.0mm", "0.5mm")


def _evaluate_settling_ablation() -> list[dict[str, Any]]:
    """Run controlled 6-DOF ablation comparing baseline vs tight tolerance vs integral trim."""
    configs: tuple[tuple[str, float, float, float, float | None], ...] = (
        ("baseline_0.005rad", 0.0, 0.005, 0.005, None),
        ("tight_0.002rad_only", 0.0, 0.002, 0.002, None),
        ("tight_0.001rad_only", 0.0, 0.001, 0.001, None),
        ("tight_0.0005rad_only", 0.0, 0.0005, 0.0005, None),
        ("ki3.0_0.0005rad_ee0.15mm", 3.0, 0.0005, 0.002, 0.00015),
    )
    rows: list[dict[str, Any]] = []
    for label, ki, ptol, vtol, ee_tol in configs:
        cell = FixtureTaskCell(arm_type="6dof", use_precision_controller=False)
        cell.controller.config = ControllerConfig(
            default_step_duration_s=cell.controller.config.default_step_duration_s,
            position_tolerance_rad=ptol,
            velocity_tolerance_rad_s=vtol,
            max_settle_steps=1500,
            integral_trim_gain_s_inv=ki,
            max_integral_trim_rad=0.03,
            cartesian_tolerance_m=ee_tol,
        )
        inst = FixtureErrorBudgetInstrumentor(cell)
        for cond in CONDITIONS:
            ctrl_xy, ctrl_dz, ctrl_yaw, final_xy, steps_list, j1_sags = [], [], [], [], [], []
            settled_cnt = 0
            t0 = time.perf_counter()
            for seed in SEEDS:
                xy, yaw = sample_bracket_pose(cond, seed)
                res, bgt = inst.run_instrumented_trial(
                    bracket_xy_m=xy,
                    bracket_yaw_deg=yaw,
                    fixture_yaw_deg=0.0,
                    condition=cond,
                    seed=seed,
                )
                assert res.placement is not None
                wp = [w for w in bgt.waypoints if w.stage == "PLACE_DESCEND"][0]
                ctrl_xy.append(float(wp.ctrl_xy_err_mm or 0.0))
                ctrl_dz.append(abs(float(wp.ctrl_dz_mm or 0.0)))
                ctrl_yaw.append(abs(float(wp.ctrl_dyaw_deg or 0.0)))
                final_xy.append(float(res.placement.xy_error_mm))
                steps_list.append(int(wp.steps_executed))
                assert wp.joint_tracking_err_rad is not None
                j1_sags.append(float(wp.joint_tracking_err_rad[1] * 1000.0))
                if wp.settled_within_tol:
                    settled_cnt += 1
            dt = time.perf_counter() - t0
            rows.append(
                {
                    "config": label,
                    "condition": cond,
                    "ki_s_inv": ki,
                    "pos_tol_rad": ptol,
                    "vel_tol_rad_s": vtol,
                    "cartesian_tol_m": ee_tol,
                    "settled_count": settled_cnt,
                    "mean_place_steps": round(float(np.mean(steps_list)), 1),
                    "mean_ctrl_xy_mm": round(float(np.mean(ctrl_xy)), 4),
                    "rms_ctrl_xy_mm": round(float(np.sqrt(np.mean(np.square(ctrl_xy)))), 4),
                    "max_ctrl_xy_mm": round(float(np.max(ctrl_xy)), 4),
                    "mean_ctrl_abs_dz_mm": round(float(np.mean(ctrl_dz)), 4),
                    "mean_ctrl_abs_yaw_deg": round(float(np.mean(ctrl_yaw)), 4),
                    "mean_j1_sag_mrad": round(float(np.mean(j1_sags)), 4),
                    "mean_final_xy_mm": round(float(np.mean(final_xy)), 4),
                    "pass_2mm": sum(1 for v in final_xy if v <= 2.0),
                    "pass_1mm": sum(1 for v in final_xy if v <= 1.0),
                    "pass_0_5mm": sum(1 for v in final_xy if v <= 0.5),
                    "wall_time_s": round(dt, 2),
                }
            )
    return rows


def _plot_phase_b_comparison(
    m13_summaries: list[dict[str, Any]],
    pa_summaries: list[dict[str, Any]],
    pb_summaries: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)
    m13_map = {(s["arm_type"], s["condition"]): s for s in m13_summaries}
    pa_map = {(s["arm_type"], s["condition"]): s for s in pa_summaries}
    pb_map = {(s["arm_type"], s["condition"]): s for s in pb_summaries}

    # Panel A: Stage progression M13 -> Phase A -> Phase B (Ctrl & Final XY on 6-DOF)
    ax = axes[0]
    cats = ["aligned\nPlaceCtrl", "aligned\nFinalXY", "randomised\nPlaceCtrl", "randomised\nFinalXY"]
    v_m13 = [
        m13_map[("6dof", "aligned_yaw")]["components"]["place_ctrl"]["xy_mag_mm"]["mean"],
        m13_map[("6dof", "aligned_yaw")]["final_xy_mm"]["mean"],
        m13_map[("6dof", "randomised_yaw")]["components"]["place_ctrl"]["xy_mag_mm"]["mean"],
        m13_map[("6dof", "randomised_yaw")]["final_xy_mm"]["mean"],
    ]
    v_pa = [
        pa_map[("6dof", "aligned_yaw")]["components"]["place_ctrl"]["xy_mag_mm"]["mean"],
        pa_map[("6dof", "aligned_yaw")]["final_xy_mm"]["mean"],
        pa_map[("6dof", "randomised_yaw")]["components"]["place_ctrl"]["xy_mag_mm"]["mean"],
        pa_map[("6dof", "randomised_yaw")]["final_xy_mm"]["mean"],
    ]
    v_pb = [
        pb_map[("6dof", "aligned_yaw")]["components"]["place_ctrl"]["xy_mag_mm"]["mean"],
        pb_map[("6dof", "aligned_yaw")]["final_xy_mm"]["mean"],
        pb_map[("6dof", "randomised_yaw")]["components"]["place_ctrl"]["xy_mag_mm"]["mean"],
        pb_map[("6dof", "randomised_yaw")]["final_xy_mm"]["mean"],
    ]
    x = np.arange(len(cats))
    w = 0.25
    bars = [
        ax.bar(x - w, v_m13, w, label="M13 Baseline", color="#d95f02", alpha=0.80),
        ax.bar(x, v_pa, w, label="M14 Phase A (Marker SE2)", color="#7570b3", alpha=0.85),
        ax.bar(x + w, v_pb, w, label="M14 Phase B (+Ctrl Trim)", color="#1b9e77", alpha=0.92),
    ]
    for grp in bars:
        for b in grp:
            h = b.get_height()
            ax.annotate(f"{h:.2f}", (b.get_x() + b.get_width() / 2, h), (0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(1.0, color="red", linestyle=":", linewidth=1.0, label="1.0 mm benchmark")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("Mean XY Error (mm)")
    ax.set_title("A. 6-DOF Controller & Total XY Progression")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.5)

    # Panel B: Settling Tolerance vs Integral Trim Ablation (6-DOF aligned Ctrl XY & Steps)
    ax2 = axes[1]
    ab_al = [r for r in ablation_rows if r["condition"] == "aligned_yaw"]
    ab_rn = [r for r in ablation_rows if r["condition"] == "randomised_yaw"]
    xa = np.arange(len(ab_al))
    lbls_ab = ["0.005\nbase", "0.002\nonly", "0.001\nonly", "0.0005\nonly", "ki=3.0\ntrim"]
    ax2.bar(xa - 0.18, [r["mean_ctrl_xy_mm"] for r in ab_al], 0.35, label="aligned Ctrl XY", color="#1b9e77", alpha=0.9)
    ax2.bar(xa + 0.18, [r["mean_ctrl_xy_mm"] for r in ab_rn], 0.35, label="randomised Ctrl XY", color="#7570b3", alpha=0.9)
    ax2.set_xticks(xa)
    ax2.set_xticklabels(lbls_ab, fontsize=8)
    ax2.set_ylabel("PLACE_DESCEND Ctrl XY Mean (mm)")
    ax2.set_title("B. Settling Tolerance vs. Integral Bias Trim")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2_r = ax2.twinx()
    ax2_r.plot(xa, [r["mean_place_steps"] for r in ab_al], "o--", color="#d95f02", label="aligned steps")
    ax2_r.set_ylabel("Mean PLACE_DESCEND Steps", color="#d95f02")
    ax2.legend(fontsize=7.5, loc="upper left")

    # Panel C: Clearance Pass Rates Across Milestones (6-DOF)
    ax3 = axes[2]
    xc = np.arange(len(CLEARANCES_MM))
    bw = 0.26
    for idx, (src, lbl, col) in enumerate(
        (
            (pa_map[("6dof", "aligned_yaw")]["clearance_pass_5deg"], "Phase A aligned", "#a6dba0"),
            (pb_map[("6dof", "aligned_yaw")]["clearance_pass_5deg"], "Phase B aligned", "#1b7837"),
            (pa_map[("6dof", "randomised_yaw")]["clearance_pass_5deg"], "Phase A randomised", "#c2a5cf"),
            (pb_map[("6dof", "randomised_yaw")]["clearance_pass_5deg"], "Phase B randomised", "#762a83"),
        )
    ):
        vals = [src[c]["pass_rate_pct"] for c in CLEARANCES_MM]
        ax3.bar(xc + (idx - 1.5) * 0.20, vals, 0.20, label=lbl, color=col, edgecolor="black", linewidth=0.5)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(CLEARANCES_MM)
    ax3.set_ylim(0, 112)
    ax3.set_ylabel("Pass Rate % (+/-5 deg yaw)")
    ax3.set_title("C. Fixture Clearance Pass Rates (Phase A -> B)")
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
    pa_results = json.loads((benchmarks_dir / "m14_phase_a_results.json").read_text(encoding="utf-8"))
    m13_trial_map = {(t["arm_type"], t["condition"], int(t["seed"])): t for t in m13_ref["trials"]}

    ablation_rows = _evaluate_settling_ablation()

    pb_trials: list[dict[str, Any]] = []
    pb_summaries: list[dict[str, Any]] = []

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
                elapsed_steps_list.append(int(res.elapsed_steps))
                assert res.placement is not None
                if arm_type == "3dof":
                    ref3 = m13_trial_map[("3dof", condition, seed)]
                    if (
                        abs(res.placement.xy_error_mm - ref3["placement"]["xy_error_mm"]) > 1e-3
                        or abs(res.placement.signed_yaw_error_deg - ref3["placement"]["signed_yaw_error_deg"]) > 1e-3
                    ):
                        raise AssertionError(f"3-DOF baseline altered in ({condition}, {seed})")
                if (budget.closure_residual_xy_mm or 0.0) > 1e-6 or (budget.closure_residual_yaw_deg or 0.0) > 1e-6:
                    raise AssertionError("Phase B closure residual exceeded 1e-6")

                for c_key in CLEARANCES_MM:
                    if res.placement.clearance_pass[c_key]:
                        pass_5deg[c_key] += 1
                    if res.placement.tight_yaw_clearance_pass[c_key]:
                        pass_2deg[c_key] += 1

                group_budgets.append(budget)
                pb_trials.append(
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
            pb_summaries.append(summary)

    out_json = benchmarks_dir / "m14_phase_b_results.json"
    out_csv = benchmarks_dir / "m14_phase_b_summary.csv"
    out_png = benchmarks_dir / "m14_phase_b_comparison.png"

    payload = {
        "milestone": "M14 Phase B — Precision Controller Integral Trim & Cartesian Settling",
        "preserved_3dof_baseline": True,
        "seeds": list(SEEDS),
        "conditions": list(CONDITIONS),
        "arms": list(ARMS),
        "controller_ablation": ablation_rows,
        "summary": pb_summaries,
        "trials": pb_trials,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "arm_type",
                "condition",
                "place_ctrl_xy_mean_mm",
                "place_ctrl_xy_rms_mm",
                "place_ctrl_xy_max_mm",
                "place_ctrl_abs_yaw_mean_deg",
                "final_xy_mean_mm",
                "final_xy_rms_mm",
                "final_xy_max_mm",
                "final_abs_yaw_mean_deg",
                "mean_elapsed_steps",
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
        for s in pb_summaries:
            pc = s["components"]["place_ctrl"]
            c5 = s["clearance_pass_5deg"]
            writer.writerow(
                [
                    s["arm_type"],
                    s["condition"],
                    pc["xy_mag_mm"]["mean"],
                    pc["xy_mag_mm"]["rms"],
                    pc["xy_mag_mm"]["max"],
                    pc["abs_yaw_deg"]["mean"],
                    s["final_xy_mm"]["mean"],
                    s["final_xy_mm"]["rms"],
                    s["final_xy_mm"]["max"],
                    s["final_abs_yaw_deg"]["mean"],
                    s["mean_elapsed_steps"],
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

    _plot_phase_b_comparison(
        base_budget["summary"],
        pa_results["summary"],
        pb_summaries,
        ablation_rows,
        out_png,
    )

    print("\n=== M14 PHASE B CONTROLLER ABLATION (6-DOF, 10 SEEDS) ===")
    for r in ablation_rows:
        print(
            f"  {r['config']:25s} | {r['condition']:14s} | set={r['settled_count']:2d}/10 steps={r['mean_place_steps']:6.1f} | "
            f"ctrl_xy={r['mean_ctrl_xy_mm']:.3f} (rms={r['rms_ctrl_xy_mm']:.3f}, max={r['max_ctrl_xy_mm']:.3f}) | "
            f"dz={r['mean_ctrl_abs_dz_mm']:.3f} | final={r['mean_final_xy_mm']:.3f}mm (2/1/0.5={r['pass_2mm']}/{r['pass_1mm']}/{r['pass_0_5mm']})"
        )

    print("\n=== M14 PHASE B END-TO-END FIXTURE BENCHMARK (40 TRIALS) ===")
    for s in pb_summaries:
        pc = s["components"]["place_ctrl"]
        c5 = s["clearance_pass_5deg"]
        print(
            f"[{s['arm_type']} | {s['condition']}] Ctrl={pc['xy_mag_mm']['mean']:.3f} (max={pc['xy_mag_mm']['max']:.3f}) mm | "
            f"FinalXY mean={s['final_xy_mm']['mean']:.3f} rms={s['final_xy_mm']['rms']:.3f} max={s['final_xy_mm']['max']:.3f} mm | "
            f"Steps={s['mean_elapsed_steps']:.0f} ({s['mean_trial_wall_s']:.2f}s) | "
            f"Pass 5/2/1/0.5mm = {c5['5.0mm']['pass_count']}/10, {c5['2.0mm']['pass_count']}/10, "
            f"{c5['1.0mm']['pass_count']}/10, {c5['0.5mm']['pass_count']}/10"
        )
    print(f"Saved: {out_json}\nSaved: {out_csv}\nSaved: {out_png}")


if __name__ == "__main__":
    main()
