"""M22 live telemetry demo.

Headless (CI / reproducible capture):  python3 experiments/run_m22_live_demo.py --headless --scenario slip [--jsonl out.jsonl] [--hud]
Interactive HUD (TTY):                 python3 experiments/run_m22_live_demo.py
  keys: [n]oise [d]rift [s]lip [o]cclude [j]am [c]lear [q]uit  (faults apply tick-synchronously; jam/drift/noise persist
  until [c]; slip/occlude are one-shot). MuJoCo simulation only.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT):
    sys.path.insert(0, str(p))

from application import FixtureTaskCell  # noqa: E402
from manipulation.compliance import InsertionConfig  # noqa: E402
from task_execution.cell_ops import CellOps  # noqa: E402
from telemetry import FaultInjector, TelemetryStream  # noqa: E402
from telemetry.hud import LiveHUD, render  # noqa: E402
from telemetry.recorder import TelemetryRecorder, run_instrumented_mission  # noqa: E402
from telemetry.scenarios import SCENARIOS, run_scenario  # noqa: E402

KEYMAP = {"n": "noise", "d": "drift", "s": "slip", "o": "occlude", "j": "jam", "c": "clear"}


def limits_for(ops) -> dict:
    ins = InsertionConfig()
    return {"gate_mm": ops.clearance_budget_mm, "drift_mm": 1.0, "force_n": ins.f_abort_n, "slip_mm": ins.slip_abort_mm}


def key_thread(inj: FaultInjector, stop: threading.Event) -> None:
    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while not stop.is_set():
            if select.select([sys.stdin], [], [], 0.1)[0]:
                ch = sys.stdin.read(1).lower()
                if ch == "q":
                    stop.set()
                elif ch in KEYMAP:
                    inj.submit(KEYMAP[ch])
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def interactive(cell) -> None:
    if not sys.stdin.isatty():
        sys.exit("interactive mode needs a TTY; use --headless --scenario <name>")
    inj, stop = FaultInjector(), threading.Event()
    stream = TelemetryStream()
    rec = TelemetryRecorder(stream, inj)
    threading.Thread(target=key_thread, args=(inj, stop), daemon=True).start()
    hud = None
    try:
        while not stop.is_set():
            ops = CellOps(cell, insertion=InsertionConfig(), seed=1)
            if hud is None:
                hud = LiveHUD(stream, rec.kpis, limits_for(ops))
            run_instrumented_mission(ops, ops.tree_config(), rec)
    finally:
        if hud:
            hud.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default="nominal")
    ap.add_argument("--jsonl", help="export every telemetry frame as JSON lines")
    ap.add_argument("--hud", action="store_true", help="headless: print one final HUD snapshot")
    a = ap.parse_args()
    cell = FixtureTaskCell(arm_type="6dof")
    if not a.headless:
        return interactive(cell)
    r = run_scenario(cell, a.scenario, a.jsonl)
    exp = SCENARIOS[a.scenario]
    print(f"scenario={a.scenario} outcome={r.outcome} (expected {exp[1]}, recovery: {exp[2]}) "
          f"frames={r.stream.count} fault={r.bb.get('fault')} reason={r.bb.get('fail_reason')!r}")
    if a.hud:
        ops_lim = {"gate_mm": 0.5, "drift_mm": 1.0, "force_n": 12.0, "slip_mm": 2.0}
        print(render(r.stream.latest, r.stream.frames(), r.recorder.kpis, ops_lim, keys=False))


if __name__ == "__main__":
    main()
