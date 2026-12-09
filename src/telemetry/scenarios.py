"""Reproducible demo scenarios: each is a list of fault commands armed at tick 0."""

from __future__ import annotations

from dataclasses import dataclass

from manipulation.compliance import InsertionConfig
from task_execution.cell_ops import CellOps
from telemetry.fault_injector import FaultInjector
from telemetry.recorder import TelemetryRecorder, run_instrumented_mission
from telemetry.stream import TelemetryStream

# name -> (commands, expected outcome, expected recovery)
SCENARIOS = {
    "nominal": ((), "SUCCESS", "none"),
    "noise": ((("noise", None),), "SUCCESS", "reobserve"),
    "occlude": ((("occlude", None),), "SUCCESS", "reobserve"),
    "drift": ((("drift", None),), "FAILED_SAFE_STOP", "recalibrate -> stop"),
    "slip": ((("slip", None),), "SUCCESS", "regrasp + replace"),
    "jam": ((("jam", None),), "FAILED_SAFE_STOP", "stop"),
}


@dataclass
class ScenarioResult:
    name: str
    outcome: str
    bb: object
    trace: list
    stream: TelemetryStream
    recorder: TelemetryRecorder


def run_scenario(cell, name: str, jsonl_path=None, on_frame=None, seed: int = 1, viewer=None, stream=None, kpis=None, keep_arm: bool = False) -> ScenarioResult:
    cmds = SCENARIOS[name][0]
    inj = FaultInjector()
    for cmd, val in cmds:
        inj.submit(cmd, val)
    own_stream = stream is None  # a caller-supplied stream spans cycles: the caller closes it
    stream = stream or TelemetryStream(jsonl_path=jsonl_path)
    if on_frame:
        stream.subscribe(on_frame)
    ops = CellOps(cell, insertion=InsertionConfig(), seed=seed, viewer=viewer, keep_arm=keep_arm)
    rec = TelemetryRecorder(stream, inj, **({'kpis': kpis} if kpis is not None else {}))
    outcome, bb, trace = run_instrumented_mission(ops, ops.tree_config(), rec)
    if own_stream:
        stream.close()
    return ScenarioResult(name, outcome, bb, trace, stream, rec)
