"""M13 Step 7: Head-to-head 3-DOF vs. 6-DOF precision fixture benchmark across swept clearances."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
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

from application import FixtureTaskCell, FixtureTrialResult, sample_bracket_pose  # noqa: E402
from tools.wilson_ci import wilson_ci  # noqa: E402

SEEDS: tuple[int, ...] = (7, 17, 27, 37, 47, 57, 67, 77, 87, 97)
CONDITIONS: tuple[str, ...] = ("aligned_yaw", "randomised_yaw")
ARMS: tuple[str, ...] = ("3dof", "6dof")
CLEARANCES_MM: tuple[str, ...] = ("5.0mm", "2.0mm", "1.0mm", "0.5mm")


def _trial_to_dict(res: FixtureTrialResult) -> dict[str, Any]:
    pl = res.placement
    return {
        "arm_type": res.arm_type,
        "condition": res.condition,
        "seed": res.seed,
        "initial_bracket_xyz_m": [round(v, 6) for v in res.initial_bracket_xyz_m],
        "initial_bracket_yaw_deg": round(res.initial_bracket_yaw_deg, 4),
        "target_fixture_xyz_m": [round(v, 6) for v in res.target_fixture_xyz_m],
        "target_fixture_yaw_deg": round(res.target_fixture_yaw_deg, 4),
        "perception_xy_error_mm": (
            round(res.perception_xy_error_mm, 4) if res.perception_xy_error_mm is not None else None
        ),
        "perception_yaw_error_deg": (
            round(res.perception_yaw_error_deg, 4) if res.perception_yaw_error_deg is not None else None
        ),
        "executed": res.executed,
        "abort_reason": res.abort_reason,
        "elapsed_steps": res.elapsed_steps,
        "placement": None
        if pl is None
        else {
            **asdict(pl),
            "abs_yaw_error_deg": abs(pl.signed_yaw_error_deg),
        },
    }


def _summarize_group(rows: list[dict[str, Any]], arm_type: str, condition: str) -> dict[str, Any]:
    n = len(rows)
    executed = sum(1 for r in rows if r["executed"])
    perc_xy = [r["perception_xy_error_mm"] for r in rows if r["perception_xy_error_mm"] is not None]
    perc_yaw = [abs(r["perception_yaw_error_deg"]) for r in rows if r["perception_yaw_error_deg"] is not None]

    placements = [r["placement"] for r in rows if r["placement"] is not None]
    xy_errs = [p["xy_error_mm"] for p in placements]
    z_errs = [abs(p["z_error_mm"]) for p in placements]
    yaw_errs = [abs(p["signed_yaw_error_deg"]) for p in placements]
    tilt_errs = [p["tilt_error_deg"] for p in placements]

    clearances_summary: dict[str, Any] = {}
    tight_summary: dict[str, Any] = {}
    for c_key in CLEARANCES_MM:
        k = sum(1 for r in rows if r["placement"] is not None and r["placement"]["clearance_pass"][c_key])
        rate, ci_lo, ci_hi = wilson_ci(k, n)
        clearances_summary[c_key] = {
            "pass_count": k,
            "total": n,
            "pass_rate_pct": round(rate, 2),
            "wilson_95_ci_pct": [round(ci_lo, 2), round(ci_hi, 2)],
        }
        kt = sum(
            1
            for r in rows
            if r["placement"] is not None and r["placement"]["tight_yaw_clearance_pass"][c_key]
        )
        t_rate, t_lo, t_hi = wilson_ci(kt, n)
        tight_summary[c_key] = {
            "pass_count": kt,
            "total": n,
            "pass_rate_pct": round(t_rate, 2),
            "wilson_95_ci_pct": [round(t_lo, 2), round(t_hi, 2)],
        }

    return {
        "arm_type": arm_type,
        "condition": condition,
        "n_trials": n,
        "executed_count": executed,
        "mean_perception_xy_mm": round(float(np.mean(perc_xy)), 3) if perc_xy else None,
        "mean_perception_abs_yaw_deg": round(float(np.mean(perc_yaw)), 3) if perc_yaw else None,
        "xy_error_mm": {
            "mean": round(float(np.mean(xy_errs)), 3),
            "std": round(float(np.std(xy_errs)), 3),
            "median": round(float(np.median(xy_errs)), 3),
            "max": round(float(np.max(xy_errs)), 3),
        }
        if xy_errs
        else None,
        "abs_z_error_mm": {
            "mean": round(float(np.mean(z_errs)), 3),
            "max": round(float(np.max(z_errs)), 3),
        }
        if z_errs
        else None,
        "abs_yaw_error_deg": {
            "mean": round(float(np.mean(yaw_errs)), 3),
            "std": round(float(np.std(yaw_errs)), 3),
            "median": round(float(np.median(yaw_errs)), 3),
            "max": round(float(np.max(yaw_errs)), 3),
        }
        if yaw_errs
        else None,
        "tilt_error_deg": {
            "mean": round(float(np.mean(tilt_errs)), 3),
            "max": round(float(np.max(tilt_errs)), 3),
        }
        if tilt_errs
        else None,
        "clearance_pass_5deg_gate": clearances_summary,
        "clearance_pass_2deg_gate": tight_summary,
    }


def _plot_results(
    trials: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=160)

    # Panel A: Swept clearance pass rates with 95% Wilson CIs
    ax = axes[0]
    x = np.arange(len(CLEARANCES_MM))
    width = 0.20
    configs = [
        ("3dof", "aligned_yaw", "3-DOF (aligned)", "#d95f02", 0.55),
        ("6dof", "aligned_yaw", "6-DOF (aligned)", "#1b9e77", 0.90),
        ("3dof", "randomised_yaw", "3-DOF (randomised)", "#e7298a", 0.55),
        ("6dof", "randomised_yaw", "6-DOF (randomised)", "#7570b3", 0.90),
    ]
    summary_map = {(s["arm_type"], s["condition"]): s for s in summaries}
    for idx, (arm, cond, label, color, alpha) in enumerate(configs):
        s = summary_map[(arm, cond)]
        vals = [s["clearance_pass_5deg_gate"][c]["pass_rate_pct"] for c in CLEARANCES_MM]
        err_lo = [vals[i] - s["clearance_pass_5deg_gate"][c]["wilson_95_ci_pct"][0] for i, c in enumerate(CLEARANCES_MM)]
        err_hi = [s["clearance_pass_5deg_gate"][c]["wilson_95_ci_pct"][1] - vals[i] for i, c in enumerate(CLEARANCES_MM)]
        offset = (idx - 1.5) * width
        ax.bar(
            x + offset,
            vals,
            width=width,
            label=label,
            color=color,
            alpha=alpha,
            yerr=[err_lo, err_hi],
            capsize=3,
            edgecolor="black",
            linewidth=0.6,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(CLEARANCES_MM)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Fixture Placement Pass Rate (% +/- 95% Wilson CI)")
    ax.set_xlabel("Radial XY Clearance Tolerance (+/- 5 deg yaw gate)")
    ax.set_title("A. Swept Clearance Pass Rate: 3-DOF vs. 6-DOF (MuJoCo)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="upper right")

    # Panel B: Scatter of XY error (mm) vs |yaw error| (deg)
    ax2 = axes[1]
    styles = {
        ("3dof", "aligned_yaw"): ("3-DOF aligned", "#d95f02", "o"),
        ("6dof", "aligned_yaw"): ("6-DOF aligned", "#1b9e77", "s"),
        ("3dof", "randomised_yaw"): ("3-DOF randomised", "#e7298a", "^"),
        ("6dof", "randomised_yaw"): ("6-DOF randomised", "#7570b3", "D"),
    }
    for (arm, cond), (label, color, marker) in styles.items():
        pts = [r["placement"] for r in trials if r["arm_type"] == arm and r["condition"] == cond and r["placement"] is not None]
        xs = [p["xy_error_mm"] for p in pts]
        ys = [abs(p["signed_yaw_error_deg"]) for p in pts]
        ax2.scatter(xs, ys, label=label, color=color, marker=marker, s=52, alpha=0.85, edgecolors="black", linewidths=0.5)

    ax2.axvline(5.0, color="gray", linestyle="--", linewidth=1.0, label="5.0 mm / 5.0 deg gate")
    ax2.axhline(5.0, color="gray", linestyle="--", linewidth=1.0)
    ax2.axvline(2.0, color="#1b9e77", linestyle=":", linewidth=1.0, label="2.0 mm / 2.0 deg gate")
    ax2.axhline(2.0, color="#1b9e77", linestyle=":", linewidth=1.0)
    ax2.set_xlabel("XY Position Error in Fixture Frame (mm)")
    ax2.set_ylabel("Absolute Yaw Error in Fixture Frame (deg)")
    ax2.set_title("B. Position vs. Orientation Errors Across 40 Trials")
    ax2.set_xlim(0.0, max(12.0, ax2.get_xlim()[1]))
    ax2.set_ylim(-2.0, max(12.0, ax2.get_ylim()[1]))
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    cells = {arm: FixtureTaskCell(arm_type=arm) for arm in ARMS}
    trials: list[dict[str, Any]] = []

    for arm in ARMS:
        cell = cells[arm]
        fix_xy = tuple(float(v) for v in cell.fixture_cfg["center_xy_m"])
        fix_yaw = float(cell.fixture_cfg["yaw_deg"])
        for cond in CONDITIONS:
            for seed in SEEDS:
                b_xy, b_yaw_deg = sample_bracket_pose(cond, seed, fixture_xy_m=fix_xy, fixture_yaw_deg=fix_yaw)
                res = cell.run_trial(
                    bracket_xy_m=b_xy,
                    bracket_yaw_deg=b_yaw_deg,
                    fixture_yaw_deg=fix_yaw,
                    condition=cond,
                    seed=seed,
                )
                row = _trial_to_dict(res)
                trials.append(row)
                pl = row["placement"]
                xy_s = f"{pl['xy_error_mm']:.2f}mm" if pl else "NA"
                yaw_s = f"{pl['abs_yaw_error_deg']:.2f}deg" if pl else "NA"
                pass5 = pl["clearance_pass"]["5.0mm"] if pl else False
                print(
                    f"[{arm:4s} | {cond:14s} | seed={seed:2d}] "
                    f"exec={row['executed']} xy={xy_s} yaw={yaw_s} 5mm={pass5}"
                )

    summaries = [
        _summarize_group([r for r in trials if r["arm_type"] == arm and r["condition"] == cond], arm, cond)
        for cond in CONDITIONS
        for arm in ARMS
    ]

    out_dir = _ROOT_DIR / "benchmarks"
    json_path = out_dir / "m13_fixture_results.json"
    csv_path = out_dir / "m13_fixture_summary.csv"
    png_path = out_dir / "m13_fixture_comparison.png"

    payload = {
        "benchmark": "M13 precision fixture pick-and-place (MuJoCo simulation)",
        "seeds": list(SEEDS),
        "conditions": list(CONDITIONS),
        "arms": list(ARMS),
        "summary": summaries,
        "trials": trials,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "arm_type",
            "condition",
            "n_trials",
            "executed",
            "mean_xy_mm",
            "std_xy_mm",
            "mean_abs_yaw_deg",
            "max_abs_yaw_deg",
            "mean_tilt_deg",
            "pass_5.0mm",
            "ci95_5.0mm",
            "pass_2.0mm",
            "pass_1.0mm",
            "pass_0.5mm",
        ])
        for s in summaries:
            g5 = s["clearance_pass_5deg_gate"]
            writer.writerow([
                s["arm_type"],
                s["condition"],
                s["n_trials"],
                s["executed_count"],
                s["xy_error_mm"]["mean"],
                s["xy_error_mm"]["std"],
                s["abs_yaw_error_deg"]["mean"],
                s["abs_yaw_error_deg"]["max"],
                s["tilt_error_deg"]["mean"],
                f"{g5['5.0mm']['pass_count']}/{g5['5.0mm']['total']}",
                f"[{g5['5.0mm']['wilson_95_ci_pct'][0]}, {g5['5.0mm']['wilson_95_ci_pct'][1]}]",
                f"{g5['2.0mm']['pass_count']}/{g5['2.0mm']['total']}",
                f"{g5['1.0mm']['pass_count']}/{g5['1.0mm']['total']}",
                f"{g5['0.5mm']['pass_count']}/{g5['0.5mm']['total']}",
            ])

    _plot_results(trials, summaries, png_path)
    print("\n--- M13 SUMMARY ---")
    print(json.dumps(summaries, indent=2))
    print(f"Saved: {json_path}, {csv_path}, {png_path}")


if __name__ == "__main__":
    main()
