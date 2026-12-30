"""M21 robustness: stiff vs compliant insertion success rate under small random placement offsets.

``run_m21_insertion_benchmark.py`` does one run per offset, but near the capture boundary (6.5-7.5 mm) the outcome
flips with 0.1 mm changes and between platforms. Here every nominal Y offset gets N trials with uniform XY jitter.
Both modes see the same jitter (paired). Reports Wilson 95 % CIs for success and the peak force of both modes.

Contact outcomes are platform-dependent, so the output name carries the platform:
benchmarks/m21_insertion_robustness_<system>.json.  MuJoCo simulation only.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT):
    sys.path.insert(0, str(p))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from application import FixtureTaskCell  # noqa: E402
from manipulation.compliance import InsertionConfig  # noqa: E402
from task_execution.cell_ops import CellOps  # noqa: E402
from task_execution.fixture_tree import SUCCESS, run_fixture_mission  # noqa: E402
from tools.wilson_ci import wilson_ci  # noqa: E402

MODES = ("stiff", "compliant")
_cell = None


def _init() -> None:
    global _cell
    _cell = FixtureTaskCell(arm_type="6dof")


def _trial(job: tuple[float, int, float, float]) -> list[dict]:
    nominal, trial, dx, dy = job
    rows = []
    for mode in MODES:
        ops = CellOps(_cell, insertion=InsertionConfig(compliant=mode == "compliant"), place_offset_mm=(dx, nominal + dy))
        outcome, bb, _ = run_fixture_mission(ops)
        r = getattr(ops, "insertion", None)  # None if the mission stopped before the insertion
        rows.append({
            "nominal_mm": nominal, "trial": trial, "dx_mm": dx, "dy_mm": dy, "mode": mode,
            "success": outcome == SUCCESS, "outcome": outcome, "insertion": r.kind if r else None,
            "fail_reason": bb.get("fail_reason"),
            "peak_force_n": r.peak_force_n if r else None, "peak_lateral_n": r.peak_lateral_n if r else None,
        })
    return rows


def _median(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def summarise(rows: list[dict], offsets: list[float]) -> list[dict]:
    out = []
    for off in offsets:
        by = {m: {r["trial"]: r for r in rows if r["nominal_mm"] == off and r["mode"] == m} for m in MODES}
        # Force is also compared on trials where both modes succeed: a jam stops early and can hide a high force.
        both = [t for t in by["stiff"] if all(by[m][t]["success"] for m in MODES)]
        for mode in MODES:
            rs = by[mode]
            k = sum(r["success"] for r in rs.values())
            rate, lo, hi = wilson_ci(k, len(rs))
            out.append({
                "nominal_mm": off, "mode": mode, "successes": k, "trials": len(rs),
                "success_pct": rate, "wilson_95_pct": [lo, hi],
                "median_peak_force_n": _median([r["peak_force_n"] for r in rs.values()]),
                "both_succeed_trials": len(both),
                "median_peak_force_both_succeed_n": _median([rs[t]["peak_force_n"] for t in both]),
            })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offsets", type=float, nargs="+", default=[0.0, 4.0, 6.0, 6.5, 7.0, 7.5, 8.0], help="nominal Y offsets (mm)")
    ap.add_argument("--trials", type=int, default=30, help="jittered trials per offset")
    ap.add_argument("--jitter", type=float, default=0.25, help="uniform +/- jitter on X and Y (mm)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4, help="worker processes")
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / f"m21_insertion_robustness_{platform.system().lower()}.json")
    args = ap.parse_args()
    if args.trials < 1 or args.jobs < 1:
        ap.error("--trials and --jobs must be at least 1")

    offsets = list(dict.fromkeys(args.offsets))
    # Same jitter set at every offset, drawn up front: results do not depend on --jobs.
    jitter = np.random.default_rng(args.seed).uniform(-args.jitter, args.jitter, size=(args.trials, 2))
    jobs = [(off, i, float(dx), float(dy)) for off in offsets for i, (dx, dy) in enumerate(jitter)]
    rows: list[dict] = []
    t0 = time.time()
    with get_context("spawn").Pool(args.jobs, initializer=_init) as pool:
        for n, pair in enumerate(pool.imap(_trial, jobs), 1):
            rows.extend(pair)
            if n % 10 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} pairs, {time.time() - t0:.0f} s", flush=True)

    summary = summarise(rows, offsets)
    args.out.write_text(json.dumps({
        "platform": platform.platform(), "machine": platform.machine(), "mujoco": mujoco.__version__,
        "seed": args.seed, "jitter_mm": args.jitter, "summary": summary, "rows": rows,
    }, indent=2) + "\n", encoding="utf-8")

    def fmt(v: float | None) -> str:
        return "-" if v is None else f"{v:.1f}"

    print(f"\n{'off':>4} {'mode':>9} {'k/N':>7} {'success, Wilson 95 %':>24} {'F med':>6} {'F med, both succeed':>20}")
    for s in summary:
        lo, hi = s["wilson_95_pct"]
        both = f"{fmt(s['median_peak_force_both_succeed_n'])} (n={s['both_succeed_trials']})"
        ci = f"{s['success_pct']:.0f} [{lo:.1f}, {hi:.1f}]"
        print(f"{s['nominal_mm']:4.1f} {s['mode']:>9} {s['successes']:>3}/{s['trials']:<3} {ci:>24} {fmt(s['median_peak_force_n']):>6} {both:>20}")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
