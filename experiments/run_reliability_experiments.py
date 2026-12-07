"""M12/M12.1 repeatable reliability benchmark comparing baseline vs verified+recovery inspection."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_ROOT_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _ROOT_DIR / "src"
for _p in (_SRC_DIR, _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from application import ReliableInspectionRunner  # noqa: E402
from inspection import InspectionRunSummary  # noqa: E402
from manipulation import FaultConfig, FaultType  # noqa: E402
from recovery import (  # noqa: E402
    CombinedFaultScenario,
    PerceptionFaultConfig,
    PerceptionFaultType,
    RecoveryPolicy,
)
from tools.wilson_ci import wilson_ci  # noqa: E402

logger = logging.getLogger(__name__)
BENCHMARKS_DIR = _ROOT_DIR / "benchmarks"
DEFAULT_SEEDS: tuple[int, ...] = (7, 17, 27, 37, 47, 57, 67, 77, 87, 97)


@dataclass(frozen=True)
class BenchmarkCondition:
    """One controlled experimental condition run in both baseline and proposed modes."""

    name: str
    description: str
    object_name: str | None
    randomise: bool
    expected_parts_per_trial: int
    scenario: CombinedFaultScenario
    defect_overrides: dict[str, str | None] | None = None
    expect_perception_fault: bool = False
    expect_manipulation_fault: bool = False


def default_benchmark_conditions() -> tuple[BenchmarkCondition, ...]:
    return (
        BenchmarkCondition(
            name="nominal_randomised",
            description="6 randomised parts + varied 5-shape cracks",
            object_name=None,
            randomise=True,
            expected_parts_per_trial=6,
            scenario=CombinedFaultScenario(name="nominal"),
        ),
        BenchmarkCondition(
            name="false_positive_bin",
            description="6 randomised parts + injected false positive in defect_bin",
            object_name=None,
            randomise=True,
            expected_parts_per_trial=6,
            scenario=CombinedFaultScenario(
                name="false_positive_bin",
                perception_fault=PerceptionFaultConfig(
                    fault_type=PerceptionFaultType.FALSE_POSITIVE_BIN,
                    transient=True,
                    false_positive_xy_m=(0.45, 0.305),
                ),
            ),
            expect_perception_fault=True,
        ),
        BenchmarkCondition(
            name="missed_detection",
            description="6 randomised parts with transient missed detection on glance 1",
            object_name=None,
            randomise=True,
            expected_parts_per_trial=6,
            scenario=CombinedFaultScenario(
                name="missed_detection",
                perception_fault=PerceptionFaultConfig(
                    fault_type=PerceptionFaultType.MISSED_DETECTION,
                    target_index=0,
                    transient=True,
                ),
            ),
            expect_perception_fault=True,
        ),
        BenchmarkCondition(
            name="localisation_offset",
            description="Randomised poses + transient -0.070 m Y localisation offset on block",
            object_name="part_block",
            randomise=True,
            expected_parts_per_trial=1,
            scenario=CombinedFaultScenario(
                name="localisation_offset",
                perception_fault=PerceptionFaultConfig(
                    fault_type=PerceptionFaultType.LOCALISATION_OFFSET,
                    target_index=-1,
                    xy_offset_m=(0.0, -0.07),
                    transient=True,
                ),
            ),
            expect_perception_fault=True,
        ),
        BenchmarkCondition(
            name="low_friction_slip",
            description="Randomised poses + transient gripper friction drop (mu=0.020) on block",
            object_name="part_block",
            randomise=True,
            expected_parts_per_trial=1,
            scenario=CombinedFaultScenario(
                name="low_friction_slip",
                manipulation_fault=FaultConfig(fault_type=FaultType.LOW_FRICTION_SLIP),
                transient_manipulation_fault=True,
            ),
            expect_manipulation_fault=True,
        ),
        BenchmarkCondition(
            name="persistent_missed_grasp",
            description="Randomised poses + permanent grasp miss (bounded retry + safe stop)",
            object_name="part_block",
            randomise=True,
            expected_parts_per_trial=1,
            scenario=CombinedFaultScenario(
                name="persistent_missed_grasp",
                manipulation_fault=FaultConfig(fault_type=FaultType.MISSED_GRASP),
                transient_manipulation_fault=False,
            ),
            expect_manipulation_fault=True,
        ),
        BenchmarkCondition(
            name="uncertain_glare",
            description="Randomised poses + contrast-washed cracked block crop (UNCERTAIN policy)",
            object_name="part_block",
            randomise=True,
            expected_parts_per_trial=1,
            scenario=CombinedFaultScenario(
                name="uncertain_glare",
                perception_fault=PerceptionFaultConfig(
                    fault_type=PerceptionFaultType.UNCERTAIN_CROP_BLUR,
                    target_index=-1,
                    transient=True,
                ),
            ),
            defect_overrides={"part_block": "line"},
            expect_perception_fault=True,
        ),
    )


def aggregate_metrics(
    condition: BenchmarkCondition,
    mode: str,
    trials: list[InspectionRunSummary],
) -> dict[str, Any]:
    """Compute repeatable reliability, fault-injection, verification, recovery, and timing stats."""
    expected_total = condition.expected_parts_per_trial * len(trials)
    processed_records = [r for t in trials for r in t.records]
    total_processed = len(processed_records)
    succeeded = sum(t.succeeded for t in trials)
    recovered = sum(t.recovered for t in trials)
    failed = sum(t.failed for t in trials)
    rejected = sum(t.rejected_detections for t in trials)
    uncertain_routed = sum(t.uncertain_routed for t in trials)
    perception_faults_injected = sum(t.perception_faults_injected for t in trials)
    manipulation_faults_injected = sum(t.manipulation_faults_injected for t in trials)
    recovery_attempted = sum(t.recovery_attempted_events for t in trials)
    recovery_succeeded = sum(t.recovery_succeeded_events for t in trials)
    grasp_ok = sum(1 for r in processed_records if r.grasp_verified)
    place_ok = sum(1 for r in processed_records if r.placement_verified)
    false_pass_on_uncertain = sum(
        1
        for r in processed_records
        if r.inspection_decision == "UNCERTAIN" and r.destination_label == "PASS"
    )
    times = [t.total_time_s for t in trials]
    pose_relaxed_parts = sum(1 for r in processed_records if r.pose_relaxation_used)
    all_pose_events = [ev for r in processed_records for ev in r.pose_relaxation_events]
    pose_relaxed_steps = sum(1 for ev in all_pose_events if ev.get("relaxed"))
    pose_unreachable_steps = sum(1 for ev in all_pose_events if not ev.get("reachable", True))
    max_tilt_deg = max((r.max_tilt_deg for r in processed_records), default=0.0)

    return {
        "scenario": condition.name,
        "description": condition.description,
        "arm_type": trials[0].arm_type if trials else "3dof",
        "mode": mode,
        "trials": len(trials),
        "expected_parts": expected_total,
        "processed_parts": total_processed,
        "succeeded_parts": succeeded,
        "recovered_parts": recovered,
        "failed_parts": failed,
        "rejected_detections": rejected,
        "uncertain_routed": uncertain_routed,
        "false_pass_on_uncertain": false_pass_on_uncertain,
        "perception_faults_injected": perception_faults_injected,
        "manipulation_faults_injected": manipulation_faults_injected,
        "recovery_attempted_events": recovery_attempted,
        "recovery_succeeded_events": recovery_succeeded,
        "task_success_rate_pct": round(100.0 * succeeded / max(1, expected_total), 3),
        "grasp_success_rate_pct": round(100.0 * grasp_ok / max(1, total_processed), 3),
        "placement_success_rate_pct": round(100.0 * place_ok / max(1, total_processed), 3),
        "recovery_success_rate_pct": (
            round(100.0 * recovery_succeeded / recovery_attempted, 3)
            if recovery_attempted > 0
            else None
        ),
        "failure_rate_pct": round(100.0 * failed / max(1, expected_total), 3),
        "mean_trial_time_s": round(float(np.mean(times)), 3),
        "std_trial_time_s": round(float(np.std(times)), 3),
        "pose_relaxed_parts": pose_relaxed_parts,
        "pose_relaxed_steps": pose_relaxed_steps,
        "pose_unreachable_steps": pose_unreachable_steps,
        "max_tilt_deg": round(float(max_tilt_deg), 2),
    }


def validate_experiment_integrity(
    conditions: tuple[BenchmarkCondition, ...],
    trials_by_key: dict[tuple[str, str], list[InspectionRunSummary]],
    summary_rows: list[dict[str, Any]],
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    """Validate M12.1 scientific guarantees across all scenarios and modes."""
    fault_injection_checks: list[str] = []
    equivalence_checks: list[str] = []
    recovery_checks: list[str] = []

    for cond in conditions:
        base_trials = trials_by_key[(cond.name, "baseline")]
        prop_trials = trials_by_key[(cond.name, "proposed")]

        if len(base_trials) != len(seeds) or len(prop_trials) != len(seeds):
            raise AssertionError(f"Trial count mismatch in {cond.name}")

        for b, p, seed in zip(base_trials, prop_trials, seeds, strict=True):
            if b.seed != seed or p.seed != seed:
                raise AssertionError(
                    f"Condition seed mismatch in {cond.name}: baseline={b.seed}, proposed={p.seed}, expected={seed}"
                )
            if cond.expect_perception_fault:
                if b.perception_faults_injected < 1 or p.perception_faults_injected < 1:
                    raise AssertionError(
                        f"Perception fault not injected in {cond.name} seed={seed}: "
                        f"base={b.perception_faults_injected}, prop={p.perception_faults_injected}"
                    )
            if cond.expect_manipulation_fault:
                if b.manipulation_faults_injected < 1 or p.manipulation_faults_injected < 1:
                    raise AssertionError(
                        f"Manipulation fault not injected in {cond.name} seed={seed}: "
                        f"base={b.manipulation_faults_injected}, prop={p.manipulation_faults_injected}"
                    )

            # Every baseline trial must truly run with recovery disabled.
            if b.recovery_attempted_events != 0 or b.recovered != 0:
                raise AssertionError(f"Baseline executed recovery unexpectedly in {b.trial_name}")

            # Every RECOVERED_SUCCESS record must carry a verified recovery_history entry.
            for rec in p.records:
                if rec.final_status == "RECOVERED_SUCCESS":
                    if not rec.recovery_history or not any(a.recovered for a in rec.recovery_history):
                        raise AssertionError(
                            f"RECOVERED_SUCCESS record lacks recovered=True history in {p.trial_name}"
                        )
                if rec.inspection_decision == "UNCERTAIN" and rec.destination_label == "PASS":
                    raise AssertionError(f"Safety violation: UNCERTAIN routed to PASS in {p.trial_name}")

        equivalence_checks.append(
            f"{cond.name}: identical {len(seeds)} seeds {list(seeds)}, randomise={cond.randomise}"
        )
        if cond.expect_perception_fault or cond.expect_manipulation_fault:
            fault_injection_checks.append(
                f"{cond.name}: verified 100.000% fault injection ({len(seeds)}/{len(seeds)} trials each mode)"
            )

    for row in summary_rows:
        if row["false_pass_on_uncertain"] != 0:
            raise AssertionError(f"Quarantine safety violation in {row['scenario']} {row['mode']}")
        if row["recovery_attempted_events"] > 0:
            expected_rate = round(
                100.0 * row["recovery_succeeded_events"] / row["recovery_attempted_events"], 3
            )
            if row["recovery_success_rate_pct"] != expected_rate:
                raise AssertionError("Recovery rate calculation mismatch")
            recovery_checks.append(
                f"{row['scenario']} ({row['mode']}): "
                f"{row['recovery_succeeded_events']}/{row['recovery_attempted_events']} "
                f"= {row['recovery_success_rate_pct']:.3f}%"
            )

    return {
        "status": "PASSED",
        "num_seeds": len(seeds),
        "seeds": list(seeds),
        "total_trials": len(seeds) * len(conditions) * 2,
        "fault_injection_checks": fault_injection_checks,
        "condition_equivalence_checks": equivalence_checks,
        "recovery_accounting_checks": recovery_checks,
        "quarantine_safety_violations": 0,
    }


def save_comparison_plot(rows: list[dict[str, Any]], output_path: Path, num_seeds: int) -> None:
    """Save grouped bar charts comparing Baseline vs Proposed simulation reliability."""
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    lookup = {(r["scenario"], r["mode"]): r for r in rows}

    base_rates = [lookup[(s, "baseline")]["task_success_rate_pct"] for s in scenarios]
    prop_rates = [lookup[(s, "proposed")]["task_success_rate_pct"] for s in scenarios]
    base_times = [lookup[(s, "baseline")]["mean_trial_time_s"] for s in scenarios]
    prop_times = [lookup[(s, "proposed")]["mean_trial_time_s"] for s in scenarios]

    x = np.arange(len(scenarios))
    width = 0.36

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 8.2), constrained_layout=True)

    bars1 = ax1.bar(
        x - width / 2,
        base_rates,
        width,
        label="Baseline (No Validation / Recovery)",
        color="#d95f02",
    )
    bars2 = ax1.bar(
        x + width / 2,
        prop_rates,
        width,
        label="Proposed (Verified + Bounded Recovery)",
        color="#1b9e77",
    )
    ax1.set_ylabel("Task Success Rate (%)")
    ax1.set_title(
        f"MuJoCo Simulation Reliability Comparison: Baseline vs Proposed ({num_seeds} Random Seeds)"
    )
    ax1.set_ylim(0, 118)
    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios, rotation=20, ha="right")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right")
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax1.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax2.bar(x - width / 2, base_times, width, label="Baseline", color="#7570b3")
    ax2.bar(x + width / 2, prop_times, width, label="Proposed", color="#66a61e")
    ax2.set_ylabel("Mean Trial Execution Time (s)")
    ax2.set_title(f"Simulation Execution Time per Seeded Trial ({num_seeds} Random Seeds, Headless)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios, rotation=20, ha="right")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def run_experiments(
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    arm_type: str = "3dof",
    config_path: Path | str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    resolved_cfg = (
        Path(config_path)
        if config_path is not None
        else (_ROOT_DIR / "config" / ("sorting_6dof.yaml" if arm_type == "6dof" else "simulation.yaml"))
    )
    runner = ReliableInspectionRunner(config_path=resolved_cfg)
    conditions = default_benchmark_conditions()
    summary_rows: list[dict[str, Any]] = []
    raw_trials: list[dict[str, Any]] = []
    trials_by_key: dict[tuple[str, str], list[InspectionRunSummary]] = {}

    for cond in conditions:
        for mode in ("baseline", "proposed"):
            trials: list[InspectionRunSummary] = []
            policy = (
                RecoveryPolicy(max_pick_retries=0, max_reobserve_attempts=0, enable_recovery=False)
                if mode == "baseline"
                else RecoveryPolicy(max_pick_retries=2, max_reobserve_attempts=1, enable_recovery=True)
            )
            for seed in seeds:
                logger.info("Running [%s | %s | seed=%d]...", cond.name, mode, seed)
                res = runner.run_trial(
                    trial_name=f"{cond.name}_{mode}_seed{seed}",
                    mode=mode,
                    object_name=cond.object_name,
                    randomise=cond.randomise,
                    seed=seed,
                    fault_scenario=cond.scenario,
                    policy=policy,
                    defect_overrides=cond.defect_overrides,
                )
                trials.append(res)
                raw_trials.append(res.to_dict())

            trials_by_key[(cond.name, mode)] = trials
            summary_rows.append(aggregate_metrics(cond, mode, trials))

    validation = validate_experiment_integrity(conditions, trials_by_key, summary_rows, seeds)
    return summary_rows, raw_trials, validation


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    parser = argparse.ArgumentParser(description="Run repeatable M12/M12.1 reliability benchmarks")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--arm", choices=("3dof", "6dof"), default="3dof")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    seeds = tuple(args.seeds)

    summary_rows, raw_trials, validation = run_experiments(
        seeds=seeds,
        arm_type=args.arm,
        config_path=args.config,
    )

    BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = "task1_6dof_" if args.arm == "6dof" else ""
    json_path = BENCHMARKS_DIR / f"{prefix}reliability_results.json"
    csv_path = BENCHMARKS_DIR / f"{prefix}reliability_summary.csv"
    plot_path = BENCHMARKS_DIR / f"{prefix}reliability_comparison.png"

    json_path.write_text(
        json.dumps(
            {
                "seeds": list(seeds),
                "validation_checks": validation,
                "summary": summary_rows,
                "trials": raw_trials,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if summary_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    save_comparison_plot(summary_rows, plot_path, num_seeds=len(seeds))

    print("\n==================== M12.2 VALIDATION & BENCHMARK SUMMARY ====================")
    print(f"Seeds ({len(seeds)}): {list(seeds)} | Validation: {validation['status']}")
    print(
        f"{'Scenario':24s} | {'Mode':8s} | {'TaskOK%':8s} | {'Task 95% Wilson CI':20s} | {'Grasp%':8s} | {'Place%':8s} | {'Recov%':8s} | {'Inj':4s} | {'Fail':4s} | {'Time(s)':8s}"
    )
    print("-" * 125)
    for row in summary_rows:
        _, ci_lo, ci_hi = wilson_ci(row["succeeded_parts"], max(1, row["expected_parts"]))
        ci_str = f"[{ci_lo:6.3f}%, {ci_hi:7.3f}%]"
        rec_str = (
            f"{row['recovery_success_rate_pct']:.3f}%"
            if row["recovery_success_rate_pct"] is not None
            else "N/A"
        )
        inj = row["perception_faults_injected"] + row["manipulation_faults_injected"]
        print(
            f"{row['scenario']:24s} | {row['mode']:8s} | {row['task_success_rate_pct']:7.3f}% | "
            f"{ci_str:20s} | {row['grasp_success_rate_pct']:7.3f}% | {row['placement_success_rate_pct']:7.3f}% | "
            f"{rec_str:8s} | {inj:4d} | {row['failed_parts']:4d} | {row['mean_trial_time_s']:8.3f}"
        )
    print("==============================================================================")
    print(f"Saved JSON: {json_path}")
    print(f"Saved CSV:  {csv_path}")
    print(f"Saved Plot: {plot_path}")


if __name__ == "__main__":
    main()
