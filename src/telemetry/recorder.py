"""Wires telemetry into a BT mission without touching the engine: a trace tap sees every node tick."""

from __future__ import annotations

from dataclasses import dataclass, field
import time

from task_execution.blackboard import Blackboard
from task_execution.bt import Status
from task_execution.fixture_tree import SAFE_STOP, build_fixture_tree
from telemetry.fault_injector import FaultInjector
from telemetry.stream import TelemetryFrame, TelemetryStream

RECOVERY_KEYS = ("reobserve_attempts", "recalibrations", "grasp_retries", "place_retries")
SAMPLE_EVERY = 5  # one RUNNING frame per N insertion ticks (8 ms each)


class KPITracker:
    """Rolling cycle KPIs. ``recoveries`` counts recovery actions attempted (blackboard counter increments)."""

    def __init__(self) -> None:
        self.cycles = self.successes = self.safe_stops = self.recoveries = 0
        self._ms: list[float] = []

    def record(self, outcome: str, bb: Blackboard, cycle_ms: float) -> None:
        self.cycles += 1
        self.successes += outcome == "SUCCESS"
        self.safe_stops += outcome == SAFE_STOP
        self.recoveries += sum(1 for k, v in bb.log if k in RECOVERY_KEYS and isinstance(v, int) and v >= 1)
        self._ms.append(cycle_ms)

    @property
    def success_rate(self) -> float:
        return self.successes / self.cycles if self.cycles else 0.0

    @property
    def mean_cycle_ms(self) -> float:
        return sum(self._ms) / len(self._ms) if self._ms else 0.0


class _TraceTap(list):
    """Drop-in for the BT trace list: forwards each (node, status) to the recorder."""

    def __init__(self, rec: "TelemetryRecorder") -> None:
        super().__init__()
        self._rec = rec

    def append(self, item) -> None:
        super().append(item)
        self._rec.on_node(*item)


@dataclass
class TelemetryRecorder:
    stream: TelemetryStream
    injector: FaultInjector | None = None
    ops: object = None
    bb: Blackboard | None = None
    kpis: KPITracker = field(default_factory=KPITracker)
    tick: int = 0
    _t0: float = 0.0
    _n_sample: int = 0
    _last: dict = field(default_factory=dict)

    def start_cycle(self, ops, bb: Blackboard) -> None:
        self.ops, self.bb, self.tick, self._n_sample, self._last = ops, bb, 0, 0, {}
        self._t0 = time.perf_counter()
        ops.sample_hook = self.on_sample
        if self.injector is not None:
            self.injector.bind(ops)
            self.injector.poll(ops, 0)

    def _frame(self, node, status, outcome=None) -> TelemetryFrame:
        obs = self.bb.get("observation") if self.bb is not None else None
        L = self._last
        return TelemetryFrame(
            tick=self.tick, node=node, status=status,
            cycle_ms=(time.perf_counter() - self._t0) * 1000.0,
            sigma_mm=getattr(obs, "sigma_mm", None), marker_residual_mm=getattr(obs, "marker_residual_mm", None),
            fz_n=L.get("fz"), fxy_n=L.get("fxy"), slip_mm=L.get("slip_mm"), h_min_mm=L.get("h_min_mm"),
            faults=self.injector.active() if self.injector else (), outcome=outcome,
        )

    def on_node(self, name: str, status: str) -> None:
        self.tick += 1
        self.stream.emit(self._frame(name, status))
        if self.injector is not None:
            self.injector.poll(self.ops, self.tick)

    def on_sample(self, s: dict) -> None:
        h = s.get("h_min")
        self._last = {"fz": s["fz"], "fxy": s["fxy"], "slip_mm": s["slip_mm"],
                      "h_min_mm": None if h is None or h == float("inf") else h * 1000.0}
        if self.injector is not None:
            self.injector.poll(self.ops, self.tick)
        self._n_sample += 1
        if self._n_sample % SAMPLE_EVERY == 1:
            self.stream.emit(self._frame("Place", Status.RUNNING.value))

    def finish(self, outcome: str) -> None:
        ms = (time.perf_counter() - self._t0) * 1000.0
        self.kpis.record(outcome, self.bb, ms)
        self.ops.sample_hook = None
        self.tick += 1
        self.stream.emit(self._frame("Mission", outcome, outcome=outcome))


def run_instrumented_mission(ops, cfg, rec: TelemetryRecorder, max_ticks: int = 1000):
    """Same semantics as ``run_fixture_mission`` plus telemetry. Returns (outcome, blackboard, trace)."""
    bb = Blackboard()
    rec.start_cycle(ops, bb)
    root, trace = build_fixture_tree(ops, cfg), _TraceTap(rec)
    for _ in range(max_ticks):
        if root.tick(bb, trace) is not Status.RUNNING:
            break
    outcome = bb.get("outcome", SAFE_STOP)
    rec.finish(outcome)
    return outcome, bb, list(trace)
