"""Per-tick telemetry frames: in-memory ring buffer (live HUD) + optional JSONL export."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class TelemetryFrame:
    tick: int  # BT node-event index within the cycle (insertion samples share the index of their parent node)
    node: str  # active BT node
    status: str  # SUCCESS | FAILURE | RUNNING
    cycle_ms: float  # wall-clock ms since cycle start
    sigma_mm: float | None = None  # fused pose sigma
    marker_residual_mm: float | None = None
    fz_n: float | None = None  # contact force on part: vertical / lateral
    fxy_n: float | None = None
    slip_mm: float | None = None  # in-hand slip residual
    h_min_mm: float | None = None  # smallest CBF barrier margin (commanded state)
    faults: tuple[str, ...] = ()  # active injected faults
    outcome: str | None = None  # set only on the final frame of a cycle

    def to_dict(self) -> dict:
        d = asdict(self)
        d["faults"] = list(self.faults)
        for k, v in d.items():
            if isinstance(v, float) and not math.isfinite(v):
                d[k] = None
        return d


class TelemetryStream:
    """Ring buffer of the most recent frames, optional line-buffered JSONL sink, and subscribers."""

    def __init__(self, ring_size: int = 512, jsonl_path: str | Path | None = None) -> None:
        self._ring: deque[TelemetryFrame] = deque(maxlen=int(ring_size))
        self._subs: list[Callable[[TelemetryFrame], None]] = []
        self._fh = open(jsonl_path, "w", encoding="utf-8") if jsonl_path else None
        self.count = 0

    def subscribe(self, cb: Callable[[TelemetryFrame], None]) -> None:
        self._subs.append(cb)

    def emit(self, frame: TelemetryFrame) -> None:
        self._ring.append(frame)
        self.count += 1
        if self._fh is not None:
            self._fh.write(json.dumps(frame.to_dict(), separators=(",", ":")) + "\n")
            self._fh.flush()
        for cb in self._subs:
            cb(frame)

    def frames(self) -> list[TelemetryFrame]:
        return list(self._ring)

    @property
    def latest(self) -> TelemetryFrame | None:
        return self._ring[-1] if self._ring else None

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @staticmethod
    def read_jsonl(path: str | Path) -> list[dict]:
        with open(path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
