"""Bounded recovery policy parameters for M11 fault-aware manipulation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RecoveryPolicy:
    """Strict retry and re-observation bounds ensuring safe termination."""

    max_pick_retries: int = 2
    max_reobserve_attempts: int = 1
    stop_cell_on_exhausted_part: bool = False
    enable_recovery: bool = True

    def __post_init__(self) -> None:
        if self.max_pick_retries < 0:
            raise ValueError("max_pick_retries must be >= 0")
        if self.max_reobserve_attempts < 0:
            raise ValueError("max_reobserve_attempts must be >= 0")
