"""Compute exact 95% Wilson score confidence intervals from M12 reliability results."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def wilson_ci(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return ``(rate_pct, low_pct, high_pct)`` for ``successes / trials``."""
    if trials <= 0:
        raise ValueError(f"trials must be > 0, got {trials}")
    p = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * trials)) / trials)) / denom
    low = max(0.0, center - half)
    high = min(1.0, center + half)
    return 100.0 * p, 100.0 * low, 100.0 * high


def summarize_results(results_path: Path) -> list[dict[str, Any]]:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for entry in data["summary"]:
        k = int(entry["succeeded_parts"])
        n = int(entry["expected_parts"])
        rate_pct, lo_pct, hi_pct = wilson_ci(k, n)
        rec_att = int(entry["recovery_attempted_events"])
        rec_ok = int(entry["recovery_succeeded_events"])
        rec_ci = wilson_ci(rec_ok, rec_att) if rec_att > 0 else None
        rows.append(
            {
                "scenario": entry["scenario"],
                "mode": entry["mode"],
                "succeeded_parts": k,
                "expected_parts": n,
                "task_rate_pct": round(rate_pct, 3),
                "wilson_95_low_pct": round(lo_pct, 3),
                "wilson_95_high_pct": round(hi_pct, 3),
                "recovery_attempted": rec_att,
                "recovery_succeeded": rec_ok,
                "recovery_ci": tuple(round(v, 3) for v in rec_ci) if rec_ci else None,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute 95% Wilson CIs for reliability results.")
    parser.add_argument(
        "--results",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "benchmarks" / "reliability_results.json",
        help="Path to reliability_results.json",
    )
    args = parser.parse_args()

    rows = summarize_results(args.results)
    header = f"{'Scenario':24s} | {'Mode':8s} | {'k/N':7s} | {'Task %':8s} | {'95% Wilson CI':19s} | {'Recovery (k/N & 95% CI)':28s}"
    print(header)
    print("-" * len(header))
    for r in rows:
        ci_str = f"[{r['wilson_95_low_pct']:6.3f}%, {r['wilson_95_high_pct']:7.3f}%]"
        if r["recovery_ci"] is not None:
            r_rate, r_lo, r_hi = r["recovery_ci"]
            rec_str = f"{r['recovery_succeeded']}/{r['recovery_attempted']} ({r_rate:.3f}% [{r_lo:.3f}, {r_hi:.3f}%])"
        else:
            rec_str = "N/A"
        print(
            f"{r['scenario']:24s} | {r['mode']:8s} | {r['succeeded_parts']:2d}/{r['expected_parts']:<4d} | "
            f"{r['task_rate_pct']:7.3f}% | {ci_str:19s} | {rec_str}"
        )


if __name__ == "__main__":
    main()
