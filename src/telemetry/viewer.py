"""Adapter around a MuJoCo passive-viewer handle for code that calls ``viewer.sync()`` every physics step.

The cell's stepping primitives (``RobotController.move_to_rad``, ``GripperController``, ``_step_wait``,
``QPTaskController.step``) already accept a viewer and call ``is_running()`` / ``sync()`` per step. This proxy keeps
that contract but throttles repaints to ``fps`` and optionally paces simulation time to wall-clock, and it never
raises when the window is closed (it just reports ``is_running() == False`` so the mission aborts cleanly).
"""

from __future__ import annotations

import time


class PacedViewer:
    def __init__(self, handle, data, speed: float = 1.0, fps: float = 60.0) -> None:
        self.handle, self.data = handle, data
        self.speed = float(speed)  # sim seconds per wall second; 0 = as fast as possible
        self._period = 1.0 / float(fps)
        self._last = 0.0
        self._anchor: float | None = None  # wall time corresponding to sim time 0
        self._last_sim = 0.0
        self.closed = False
        self.syncs = 0

    def is_running(self) -> bool:
        if self.closed:
            return False
        try:
            if not self.handle.is_running():
                self.closed = True
        except Exception:  # noqa: BLE001 - window torn down underneath us
            self.closed = True
        return not self.closed

    def sync(self) -> None:
        if self.closed:
            return
        now = time.perf_counter()
        if now - self._last < self._period:
            return
        self._last = now
        sim = float(self.data.time)
        if self.speed > 0.0:
            if self._anchor is None or sim < self._last_sim:  # first call or scene reset: re-anchor
                self._anchor = now - sim / self.speed
            lag = self._anchor + sim / self.speed - now
            if lag > 0.0:
                time.sleep(min(lag, 0.1))
        self._last_sim = sim
        try:
            self.handle.sync()
            self.syncs += 1
        except Exception:  # noqa: BLE001
            self.closed = True

    def hold(self, poll_s: float = 0.03) -> None:
        """Keep the final frame on screen (and the window responsive) until the user closes it."""
        while self.is_running():
            self.sync_now()
            time.sleep(poll_s)

    def sync_now(self) -> None:
        self._last = 0.0
        self.sync()
