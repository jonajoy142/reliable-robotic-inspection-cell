"""ANSI terminal HUD (no curses/rich). ``render`` is a pure function; ``LiveHUD`` repaints in place."""

from __future__ import annotations

import re
import sys

from telemetry.stream import TelemetryFrame

R, G, Y, C, D, B, X = "\x1b[31m", "\x1b[32m", "\x1b[33m", "\x1b[36m", "\x1b[2m", "\x1b[1m", "\x1b[0m"
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_ST = {"SUCCESS": (G, "OK "), "FAILURE": (R, "FAIL"), "RUNNING": (Y, "RUN ")}


def strip_ansi(s: str) -> str:
    return _ANSI.sub("", s)


def bar(value, limit, width=20) -> str:
    """Coloured fill bar; green < 60 % of ``limit``, yellow < 100 %, red beyond."""
    if value is None:
        return D + "·" * width + X
    f = max(0.0, value / limit) if limit else 0.0
    n = min(width, int(round(f * width)))
    col = G if f < 0.6 else (Y if f < 1.0 else R)
    return col + "█" * n + D + "░" * (width - n) + X


def _fmt(v, unit="", nd=2) -> str:
    return "  --" if v is None else f"{v:.{nd}f}{unit}"


def render(frame: TelemetryFrame | None, ring: list[TelemetryFrame], kpis, limits: dict, keys: bool = True) -> str:
    """limits: gate_mm (sigma), drift_mm, force_n, slip_mm. Returns a multi-line ANSI string."""
    L = [f"{B}M22 LIVE TELEMETRY{X}"]
    if frame is None:
        return "\n".join(L + ["waiting for first tick…"])
    nodes = [f for f in ring if f.status != "RUNNING" or f.node != "Place"][-8:]
    path = " ".join(f"{_ST[f.status][0]}{f.node}{X}" if f.status in _ST else f"{C}{f.node}{X}" for f in nodes)
    out = f"  outcome {B}{frame.outcome}{X}" if frame.outcome else ""
    L.append(f"tick {frame.tick:>4}  cycle {frame.cycle_ms:7.0f} ms  node {C}{frame.node}{X} [{frame.status}]{out}")
    L.append(f"BT   {path}")
    L.append(f"σ    {bar(frame.sigma_mm, limits['gate_mm'])} {_fmt(frame.sigma_mm)} mm / gate {limits['gate_mm']:.2f}")
    L.append(f"mres {bar(frame.marker_residual_mm, limits['drift_mm'])} {_fmt(frame.marker_residual_mm)} mm / drift {limits['drift_mm']:.2f}")
    L.append(f"Fz   {bar(frame.fz_n, limits['force_n'])} {_fmt(frame.fz_n, nd=1)} N / {limits['force_n']:.0f}")
    L.append(f"Fxy  {bar(frame.fxy_n, limits['force_n'])} {_fmt(frame.fxy_n, nd=1)} N")
    L.append(f"slip {bar(frame.slip_mm, limits['slip_mm'])} {_fmt(frame.slip_mm)} mm / {limits['slip_mm']:.1f}")
    h = frame.h_min_mm
    hs = "  --" if h is None else (f"{G if h > 0 else R}{h:.1f} mm {'SAFE' if h > 0 else 'VIOLATED'}{X}")
    L.append(f"CBF  h_min {hs}")
    L.append(f"faults {R + ','.join(frame.faults) + X if frame.faults else D + 'none' + X}")
    L.append(
        f"KPI  cycles {kpis.cycles}  success {kpis.success_rate * 100:.0f}%  recoveries {kpis.recoveries}  "
        f"safe-stops {kpis.safe_stops}  mean {kpis.mean_cycle_ms:.0f} ms"
    )
    if keys:
        L.append(f"{D}[n]oise [d]rift [s]lip [o]cclude [j]am [c]lear [q]uit{X}")
    return "\n".join(L)


class LiveHUD:
    """Repaints the dashboard in place; throttled to ``min_interval_s`` except for final frames."""

    def __init__(self, stream, kpis, limits, out=None, min_interval_s: float = 0.05, keys: bool = True) -> None:
        import time

        self.stream, self.kpis, self.limits, self.keys = stream, kpis, limits, keys
        self.out = out or sys.stdout
        self._t, self._min, self._time = 0.0, min_interval_s, time.monotonic
        stream.subscribe(self.on_frame)
        self.out.write("\x1b[2J\x1b[?25l")

    def on_frame(self, f: TelemetryFrame) -> None:
        now = self._time()
        if f.outcome is None and now - self._t < self._min:
            return
        self._t = now
        self.out.write("\x1b[H" + render(f, self.stream.frames(), self.kpis, self.limits, self.keys).replace("\n", "\x1b[K\n") + "\x1b[K\n")
        self.out.flush()

    def close(self) -> None:
        self.out.write("\x1b[?25h\n")
        self.out.flush()
