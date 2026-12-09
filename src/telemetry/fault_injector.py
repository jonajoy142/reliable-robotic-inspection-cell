"""Thread-safe, tick-synchronised live fault injection (noise, drift, slip, occlude, jam, clear).

Any thread (keyboard, test) calls ``submit``; the mission thread calls ``poll(ops, tick)`` once per
telemetry tick, which is the only place faults touch ``CellOps``. With nothing submitted ``poll`` is a no-op.
"""

from __future__ import annotations

import queue
import threading

DEFAULTS = {"noise": 0.7, "drift": 3.0, "slip": 4.0, "occlude": 2, "jam": 1.0}
COMMANDS = tuple(DEFAULTS) + ("clear",)
_ONE_SHOT = ("slip", "occlude")  # self-clear once the cell consumed them


class FaultInjector:
    def __init__(self) -> None:
        self._q: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._active: dict[str, float] = {}
        self._waiting: list[tuple[int, str, float | None]] = []  # (at_tick, cmd, value), mission thread only
        self._armed: set[str] = set()
        self.log: list[tuple[int, str, float | None]] = []  # (tick, cmd, value) applied

    def submit(self, cmd: str, value: float | None = None, at_tick: int = 0) -> None:
        if cmd not in COMMANDS:
            raise ValueError(f"unknown fault command {cmd!r}; expected one of {COMMANDS}")
        self._q.put((int(at_tick), cmd, value))

    def active(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._active))

    def _apply(self, ops, cmd, value) -> None:
        if cmd == "clear":
            ops.clear_faults()
            with self._lock:
                self._active.clear()
            self._armed.clear()
            return
        v = DEFAULTS[cmd] if value is None else value
        if cmd == "noise":
            ops.set_noise(v)
        elif cmd == "drift":
            ops.set_marker_drift(v)
        elif cmd == "slip":
            ops.arm_slip(v)
        elif cmd == "occlude":
            ops.occlude(int(v))
        elif cmd == "jam":
            ops.set_jam(bool(v))
        with self._lock:
            self._active[cmd] = v
        if cmd in _ONE_SHOT:
            self._armed.add(cmd)

    def poll(self, ops, tick: int) -> list[str]:
        """Apply queued commands whose ``at_tick`` has arrived; retire consumed one-shot faults."""
        while True:
            try:
                self._waiting.append(self._q.get_nowait())
            except queue.Empty:
                break
        applied, keep = [], []
        for item in self._waiting:
            (applied if item[0] <= tick else keep).append(item)
        self._waiting = keep
        for _, cmd, value in applied:
            self._apply(ops, cmd, value)
            self.log.append((tick, cmd, value))
        if "slip" in self._armed and ops.slip_pending_mm == 0.0:
            self._armed.discard("slip")
            with self._lock:
                self._active.pop("slip", None)
        if "occlude" in self._armed and ops.occlude_pending == 0:
            self._armed.discard("occlude")
            with self._lock:
                self._active.pop("occlude", None)
        return [c for _, c, _ in applied]

    def bind(self, ops) -> None:
        """Re-apply the persistent active state to a fresh ``CellOps`` (new cycle)."""
        with self._lock:
            state = dict(self._active)
        for cmd, v in state.items():
            self._apply(ops, cmd, v)
