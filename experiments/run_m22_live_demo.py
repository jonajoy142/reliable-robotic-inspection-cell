"""M22 live telemetry demo.

Headless (CI / reproducible capture):  python3 experiments/run_m22_live_demo.py --headless --scenario slip [--jsonl out.jsonl] [--hud]
Terminal HUD (TTY):                    python3 experiments/run_m22_live_demo.py
MuJoCo viewer (macOS needs mjpython):  .venv_cv/bin/mjpython experiments/run_m22_live_demo.py --viewer --scenario jam
                                       .venv_cv/bin/mjpython experiments/run_m22_live_demo.py --viewer      (repeating cycles)
  keys (TTY): [n]oise [d]rift [s]lip [o]cclude [j]am [c]lear [q]uit  (faults apply tick-synchronously; jam/drift/noise persist
  until [c]; slip/occlude are one-shot). The viewer shows the same cell, BT, QP/compliance and telemetry as headless runs.
  TASKS (independent workflows, different MuJoCo scenes):
    --task fixture (default)  precision bracket insertion on the fixture (BT + QP/compliance + telemetry/faults)
    --task sorting            pick a part, classify it (YOLO + crack CNN) and place it in the PASS/DEFECT/UNCERTAIN bin
                              .venv_cv/bin/mjpython experiments/run_m22_live_demo.py --viewer --task sorting   (all six parts; --seed N changes poses/defects)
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
    ap.add_argument("--task", choices=("fixture", "sorting"), default="fixture",
                    help="fixture: precision bracket insertion (default). sorting: pick + classify + place into the correct bin")
    ap.add_argument("--object", default=None,
                    help="sorting: restrict the run to ONE part (e.g. part_block). Default: all six parts, one after another")
    ap.add_argument("--defect", default=None, help="sorting + --object: force a surface defect shape on that part (line, l_shape, cross, branch, chip)")
    ap.add_argument("--seed", type=int, default=1, help="sorting: seed for the randomised part poses and which 3 of 6 parts are defective")
    ap.add_argument("--headless", action="store_true", help="no UI; run --scenario (default nominal) and print a summary")
    ap.add_argument("--viewer", action="store_true", help="open the MuJoCo passive viewer (macOS: run with mjpython)")
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default=None,
                    help="scenario to run once (default: nominal when --headless; with --viewer omitted = repeating cycles)")
    ap.add_argument("--jsonl", help="export every telemetry frame as JSON lines")
    ap.add_argument("--hud", action="store_true", help="headless: print one final HUD snapshot")
    ap.add_argument("--speed", type=float, default=1.0, help="viewer: sim seconds per wall second (0 = unpaced)")
    ap.add_argument("--cycles", type=int, default=1, help="viewer + --scenario: repeat the scenario N times (arm stays put between cycles)")
    ap.add_argument("--motion-scale", type=float, default=None,
                    help="viewer: stretch free-space move durations (physics unchanged; 1 = headless timing; default 2 fixture / 3 sorting)")
    ap.add_argument("--cycle-pause", type=float, default=3.0, help="viewer: seconds to show the finished cell before the next cycle")
    ap.add_argument("--no-hold", action="store_true", help="viewer: exit when the scenario ends instead of holding the window")
    return ap


def frame_scene(handle, task: str) -> None:
    """Free camera that keeps the whole arm (pedestal to gripper), table and targets in view."""
    handle.cam.azimuth, handle.cam.elevation, handle.cam.distance = (150.0, -28.0, 1.9) if task == "fixture" else (140.0, -48.0, 2.0)  # steeper for sorting: defect marks are on the top faces
    handle.cam.lookat[:] = (0.35, 0.10, 0.45)


def sorting_runner():
    from application import ReliableInspectionRunner
    return ReliableInspectionRunner(config_path=ROOT / "config" / "sorting_6dof.yaml")


def sorting_overrides(a):
    """Only an explicit ``--object X --defect Y`` overrides the scene; otherwise defects come from the seeded randomiser."""
    return {a.object: a.defect} if (a.object and a.defect) else None


def report_sorting(a, res, viewer=None) -> None:
    for rec in res.records:
        print(f"task=sorting object={rec.sim_body_name} class={rec.yolo_class} decision={rec.inspection_decision} "
              f"bin={rec.destination_label} grasp={rec.grasp_verified} placed={rec.placement_outcome} status={rec.final_status}"
              + (f" reason={rec.failure_reason!r}" if rec.failure_reason else ""))
    print(f"processed={res.total_processed} succeeded={res.succeeded} failed={res.failed}"
          + (f" viewer_syncs={viewer.syncs}" if viewer is not None else ""))


def run_sorting(a) -> None:
    from manipulation import load_model
    runner = sorting_runner()
    model, data = load_model(runner.sim_cfg.model.path)
    # default = the benchmark's nominal_randomised condition: all six parts, seeded poses, 3 of 6 with varied defects
    kw = dict(trial_name="m22_sorting_demo", mode="proposed", object_name=a.object, seed=a.seed, randomise=True,
              defect_overrides=sorting_overrides(a), model=model, data=data)
    if not a.viewer:
        return report_sorting(a, runner.run_trial(**kw))
    try:
        import mujoco.viewer
        handle_cm = mujoco.viewer.launch_passive(model, data)
    except (ImportError, RuntimeError) as exc:
        sys.exit(f"{exc}\nOn macOS launch with:  .venv_cv/bin/mjpython experiments/run_m22_live_demo.py --viewer --task sorting")
    with handle_cm as handle:
        frame_scene(handle, "sorting")
        viewer = PacedViewer(handle, data, speed=a.speed, motion_scale=a.motion_scale or 3.0)
        viewer.sync_now()
        viewer.dwell(1.0)
        res = runner.run_trial(viewer=viewer, **kw)
        report_sorting(a, res, viewer)
        if not a.no_hold and not viewer.closed:
            print("sorting finished; the arm stays at its final pose. Close the viewer window to exit")
            viewer.hold()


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


def interactive(cell, viewer=None, cycle_pause: float = 3.0) -> None:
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
        cycle = 0
        while not stop.is_set() and (viewer is None or viewer.is_running()):
            if viewer is not None and cycle:
                viewer.dwell(cycle_pause)  # let the finished cell be inspected; the arm is NOT reset home afterwards
            ops = CellOps(cell, insertion=InsertionConfig(), seed=1, viewer=viewer, keep_arm=cycle > 0)
            cycle += 1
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
        frame_scene(handle, "fixture")
        viewer = PacedViewer(handle, cell.data, speed=args.speed, motion_scale=args.motion_scale or 2.0)
        if args.scenario is None:
            interactive(cell, viewer, args.cycle_pause)
            return
        kpis, stream = KPITracker(), TelemetryStream(jsonl_path=args.jsonl)
        hud = LiveHUD(stream, kpis, limits_for()) if sys.stdout.isatty() else None
        try:
            for i in range(max(1, args.cycles)):
                if i:
                    viewer.dwell(args.cycle_pause)
                r = run_scenario(cell, args.scenario, stream=stream, kpis=kpis, viewer=viewer, keep_arm=i > 0)
                exp = SCENARIOS[args.scenario]
                note = "  [viewer closed early: mission aborted]" if viewer.closed else ""
                print(f"cycle={i + 1} scenario={args.scenario} outcome={r.outcome} (expected {exp[1]}, recovery: {exp[2]}) "
                      f"frames={r.stream.count} viewer_syncs={viewer.syncs}{note}")
                if viewer.closed:
                    break
        finally:
            stream.close()
            if hud:
                hud.close()
        if not args.no_hold and not viewer.closed:
            print("mission finished; close the viewer window to exit")
            viewer.hold()


def main(argv=None) -> None:
    a = build_parser().parse_args(argv)
    if a.task == "sorting":
        return run_sorting(a)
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
