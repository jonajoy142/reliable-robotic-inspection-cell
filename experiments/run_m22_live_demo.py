"""M22 live telemetry demo.

Headless (CI / reproducible capture):  python3 experiments/run_m22_live_demo.py --headless --scenario slip [--jsonl out.jsonl] [--hud]
Terminal HUD (TTY):                    python3 experiments/run_m22_live_demo.py
MuJoCo viewer (macOS needs mjpython):  .venv_cv/bin/mjpython experiments/run_m22_live_demo.py --viewer --scenario jam
                                       .venv_cv/bin/mjpython experiments/run_m22_live_demo.py --viewer      (repeating cycles)
  keys (TTY): [n]oise [d]rift [s]lip [o]cclude [j]am [c]lear [q]uit  (faults apply tick-synchronously; jam/drift/noise persist
  until [c]; slip/occlude are one-shot). The viewer shows the same cell, BT, QP/compliance and telemetry as headless runs.
  MuJoCo simulation only.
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
from telemetry.recorder import KPITracker, TelemetryRecorder, run_instrumented_mission  # noqa: E402
from telemetry.scenarios import SCENARIOS, run_scenario  # noqa: E402
from telemetry.viewer import PacedViewer  # noqa: E402

KEYMAP = {"n": "noise", "d": "drift", "s": "slip", "o": "occlude", "j": "jam", "c": "clear"}


def limits_for(ops=None) -> dict:
    ins = InsertionConfig()
    gate = ops.clearance_budget_mm if ops is not None else 0.5
    return {"gate_mm": gate, "drift_mm": 1.0, "force_n": ins.f_abort_n, "slip_mm": ins.slip_abort_mm}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--headless", action="store_true", help="no UI; run --scenario (default nominal) and print a summary")
    ap.add_argument("--viewer", action="store_true", help="open the MuJoCo passive viewer (macOS: run with mjpython)")
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default=None,
                    help="scenario to run once (default: nominal when --headless; with --viewer omitted = repeating cycles)")
    ap.add_argument("--jsonl", help="export every telemetry frame as JSON lines")
    ap.add_argument("--hud", action="store_true", help="headless: print one final HUD snapshot")
    ap.add_argument("--speed", type=float, default=1.0, help="viewer: sim seconds per wall second (0 = unpaced)")
    ap.add_argument("--no-hold", action="store_true", help="viewer: exit when the scenario ends instead of holding the window")
    return ap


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


def interactive(cell, viewer=None) -> None:
    tty_ok = sys.stdin.isatty()
    if not tty_ok and viewer is None:
        sys.exit("interactive mode needs a TTY; use --headless --scenario <name>")
    inj, stop = FaultInjector(), threading.Event()
    stream = TelemetryStream()
    rec = TelemetryRecorder(stream, inj)
    if tty_ok:
        threading.Thread(target=key_thread, args=(inj, stop), daemon=True).start()
    hud = None
    try:
        while not stop.is_set() and (viewer is None or viewer.is_running()):
            ops = CellOps(cell, insertion=InsertionConfig(), seed=1, viewer=viewer)
            if viewer is not None:
                viewer.sync_now()
            if hud is None and sys.stdout.isatty():
                hud = LiveHUD(stream, rec.kpis, limits_for(ops))
            run_instrumented_mission(ops, ops.tree_config(), rec)
    finally:
        if hud:
            hud.close()


def run_with_viewer(cell, args) -> None:
    try:
        import mujoco.viewer
    except ImportError as exc:  # pragma: no cover
        sys.exit(f"mujoco.viewer unavailable: {exc}")
    try:
        handle_cm = mujoco.viewer.launch_passive(cell.model, cell.data)
    except RuntimeError as exc:  # plain `python` on macOS
        sys.exit(f"{exc}\nOn macOS launch with:  .venv_cv/bin/mjpython experiments/run_m22_live_demo.py --viewer ...")
    with handle_cm as handle:
        viewer = PacedViewer(handle, cell.data, speed=args.speed)
        if args.scenario is None:
            interactive(cell, viewer)
            return
        kpis, stream = KPITracker(), TelemetryStream(jsonl_path=args.jsonl)
        hud = LiveHUD(stream, kpis, limits_for()) if sys.stdout.isatty() else None
        try:
            r = run_scenario(cell, args.scenario, stream=stream, kpis=kpis, viewer=viewer)
        finally:
            if hud:
                hud.close()
        exp = SCENARIOS[args.scenario]
        note = "  [viewer closed early: mission aborted]" if viewer.closed else ""
        print(f"scenario={args.scenario} outcome={r.outcome} (expected {exp[1]}, recovery: {exp[2]}) "
              f"frames={r.stream.count} viewer_syncs={viewer.syncs}{note}")
        if not args.no_hold and not viewer.closed:
            print("mission finished; close the viewer window to exit")
            viewer.hold()


def main(argv=None) -> None:
    a = build_parser().parse_args(argv)
    cell = FixtureTaskCell(arm_type="6dof")
    if a.viewer:
        return run_with_viewer(cell, a)
    if not a.headless:
        return interactive(cell)
    name = a.scenario or "nominal"
    r = run_scenario(cell, name, a.jsonl)
    exp = SCENARIOS[name]
    print(f"scenario={name} outcome={r.outcome} (expected {exp[1]}, recovery: {exp[2]}) "
          f"frames={r.stream.count} fault={r.bb.get('fault')} reason={r.bb.get('fail_reason')!r}")
    if a.hud:
        print(render(r.stream.latest, r.stream.frames(), r.recorder.kpis, limits_for(), keys=False))


if __name__ == "__main__":
    main()
