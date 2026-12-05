"""Reproducible physical fault injection utilities for Milestone 5 scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging

import mujoco
import numpy as np

logger = logging.getLogger(__name__)


class FaultType(str, Enum):
    """Supported physical manipulation fault scenarios."""

    NONE = "NONE"
    MISSED_GRASP = "MISSED_GRASP"
    INSUFFICIENT_CLOSURE = "INSUFFICIENT_CLOSURE"
    LOW_FRICTION_SLIP = "LOW_FRICTION_SLIP"
    TRANSPORT_DROP = "TRANSPORT_DROP"
    WRONG_DESTINATION = "WRONG_DESTINATION"


@dataclass(frozen=True)
class FaultConfig:
    """Parameters governing a single reproducible fault injection trial."""

    fault_type: FaultType = FaultType.NONE
    grasp_xy_offset_m: tuple[float, float] = (0.0, -0.08)
    insufficient_close_width_m: float = 0.065
    low_friction_coeff: float = 0.02
    wrong_destination_offset_xy_m: tuple[float, float] = (0.12, -0.10)


class FaultInjector:
    """Applies and restores deterministic physical fault conditions on MuJoCo models."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self._saved_friction: dict[int, np.ndarray] = {}

    def apply_model_faults(
        self,
        fault: FaultConfig,
        geom_names: tuple[str, ...],
    ) -> None:
        """Apply model-level parameter faults (e.g., low contact friction)."""
        if fault.fault_type != FaultType.LOW_FRICTION_SLIP:
            return
        for name in geom_names:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid == -1:
                raise ValueError(f"Geom '{name}' not found for fault injection")
            if gid not in self._saved_friction:
                self._saved_friction[gid] = self.model.geom_friction[gid].copy()
            self.model.geom_friction[gid, 0] = float(fault.low_friction_coeff)
            self.model.geom_friction[gid, 1] = 0.0001
            self.model.geom_friction[gid, 2] = 0.00001
        logger.warning(
            "Injected LOW_FRICTION_SLIP (mu=%.3f) on geoms %s",
            fault.low_friction_coeff,
            geom_names,
        )

    def restore(self) -> None:
        """Restore any modified model parameters to their original values."""
        for gid, orig in self._saved_friction.items():
            self.model.geom_friction[gid] = orig
        self._saved_friction.clear()
