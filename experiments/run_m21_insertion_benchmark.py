"""M21 benchmark: stiff (open-loop descent) vs compliant (QP + impedance + force/slip guard) insertion.

Injects a lateral fixture-localisation error (Y, mm) and records outcome, peak contact force and placement error.
Deterministic (no sensor noise); output -> benchmarks/m21_insertion_results.json.  MuJoCo simulation only.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT):
    sys.path.insert(0, str(p))

from application import FixtureTaskCell  # noqa: E402
from manipulation.compliance import InsertionConfig  # noqa: E402
from task_execution.cell_ops import CellOps  # noqa: E402
from task_execution.fixture_tree import run_fixture_mission  # noqa: E402

OFFSETS_MM = (0.0, 4.0, 7.0, 8.0, 10.0, 12.0)


def main() -> None:
    cell = FixtureTaskCell(arm_type="6dof")
    rows = []
    for off in OFFSETS_MM:
        for mode in ("stiff", "compliant"):
            ops = CellOps(cell, insertion=InsertionConfig(compliant=(mode == "compliant")), place_offset_mm=(0.0, off))
            outcome, bb, _ = run_fixture_mission(ops)
            r = ops.insertion
            rows.append({
                "offset_mm": off, "mode": mode, "outcome": outcome, "insertion": r.kind,
                "fail_reason": bb.get("fail_reason"),
                "peak_force_n": round(r.peak_force_n, 2), "peak_lateral_n": round(r.peak_lateral_n, 2),
                "peak_slip_mm": round(r.peak_slip_mm, 3), "search_radius_mm": round(r.search_radius_used_m * 1000, 2),
                "xy_error_mm": round(ops.metrics.xy_error_mm, 2) if outcome == "SUCCESS" or hasattr(ops, "metrics") else None,
            })
    out = ROOT / "benchmarks" / "m21_insertion_results.json"
    out.write_text(json.dumps({"rows": rows}, indent=2))
    print(f"{'off':>5} {'mode':>9} {'outcome':>18} {'ins':>6} {'Fpk':>6} {'Flat':>6} {'xy_err':>7}")
    for r in rows:
        print(f"{r['offset_mm']:5.1f} {r['mode']:>9} {r['outcome']:>18} {r['insertion']:>6} {r['peak_force_n']:6.1f} {r['peak_lateral_n']:6.1f} {r['xy_error_mm']}")


if __name__ == "__main__":
    main()
