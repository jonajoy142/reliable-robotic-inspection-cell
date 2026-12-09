"""Fixed-lag information filter for a static planar pose ``[x, y, yaw]`` (M20).

Each re-observation supplies ``(z_k, R_k)``. For a static target (process noise Q = 0) the
EKF update is exactly the information-form sum over the retained window:

    Lambda = sum_k R_k^-1                      (information matrix, P = Lambda^-1)
    x      = x_ref + P sum_k R_k^-1 wrap(z_k - x_ref)     (yaw residuals wrapped to [-pi, pi])

Equivalent recursive Kalman form (used in the report): K = P^- (P^- + R)^-1,
x^+ = x^- + K wrap(z - x^-), P^+ = (I - K) P^-.  ``lag=None`` keeps all measurements;
a finite lag drops the oldest (marginalisation by forgetting), bounding drift sensitivity.
"""

from __future__ import annotations

import math

import numpy as np


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class FixedLagInformationFilter:
    def __init__(self, lag: int | None = 8) -> None:
        self.lag = lag
        self._zs: list[np.ndarray] = []
        self._Rs: list[np.ndarray] = []

    def reset(self) -> None:
        self._zs.clear()
        self._Rs.clear()

    @property
    def n(self) -> int:
        return len(self._zs)

    def update(self, xy_m, yaw_rad: float, cov: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        """Fuse one measurement; returns ``(xy_m, yaw_rad, P)``. Non-finite ``cov`` is rejected."""
        cov = np.asarray(cov, dtype=float)
        if not np.all(np.isfinite(cov)):
            raise ValueError("measurement covariance must be finite")
        self._zs.append(np.array([xy_m[0], xy_m[1], yaw_rad], dtype=float))
        self._Rs.append(0.5 * (cov + cov.T))
        if self.lag is not None and len(self._zs) > self.lag:
            self._zs.pop(0)
            self._Rs.pop(0)
        return self.estimate()

    def estimate(self) -> tuple[np.ndarray, float, np.ndarray]:
        if not self._zs:
            raise RuntimeError("no measurements")
        ref = self._zs[-1]
        info = np.zeros((3, 3))
        eta = np.zeros(3)
        for z, R in zip(self._zs, self._Rs):
            Ri = np.linalg.inv(R)
            d = z - ref
            d[2] = _wrap(d[2])
            info += Ri
            eta += Ri @ d
        P = np.linalg.inv(info)
        x = ref + P @ eta
        return x[:2].copy(), _wrap(float(x[2])), 0.5 * (P + P.T)

    @staticmethod
    def sigma_xy_mm(P: np.ndarray) -> float:
        return 1000.0 * math.sqrt(max(float(np.linalg.eigvalsh(P[:2, :2])[-1]), 0.0))
