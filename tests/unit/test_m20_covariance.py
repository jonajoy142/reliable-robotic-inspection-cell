"""M20: SE(2) fit covariance, fixed-lag information filter, and tree gating on filtered sigma."""

from __future__ import annotations

from pathlib import Path
import math
import sys
import unittest

import numpy as np

_ROOT_DIR = Path(__file__).resolve().parents[2]
for _p in (_ROOT_DIR / "src", _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from perception.bracket_localisation import BracketLocaliser, Se2Fit  # noqa: E402
from perception.pose_filter import FixedLagInformationFilter  # noqa: E402
from task_execution.fixture_tree import SAFE_STOP, SUCCESS, Observation, TreeConfig, run_fixture_mission  # noqa: E402
from tests.unit.test_m19_behavior_tree import FakeOps  # noqa: E402


class TestSe2Covariance(unittest.TestCase):
    def test_cov_matches_closed_form_for_linear_residuals(self):
        # r(x) = A x - b with known noise: cov must equal sigma_r^2 (A^T A)^-1 exactly.
        rng = np.random.default_rng(0)
        A = rng.normal(size=(200, 3))
        x_true = np.array([0.004, -0.003, 0.05])  # inside the 15 mm / 15 deg bound
        b = A @ x_true + rng.normal(0, 0.05, 200)
        fn = lambda x: A @ x - b  # noqa: E731
        fit = BracketLocaliser._solve_se2_gauss_newton(fn, np.zeros(2), 0.0)
        x_ls = np.linalg.lstsq(A, b, rcond=None)[0]
        r = A @ x_ls - b
        expected = (r @ r / (200 - 3)) * np.linalg.inv(A.T @ A)
        self.assertIsInstance(fit, Se2Fit)
        np.testing.assert_allclose(fit.cov, expected, rtol=1e-3, atol=1e-12)
        self.assertAlmostEqual(fit.sigma_r, math.sqrt(r @ r / 197), places=6)
        self.assertEqual(fit.n_residuals, 200)

    def test_cov_symmetric_psd(self):
        A = np.random.default_rng(1).normal(size=(50, 3))
        fit = BracketLocaliser._solve_se2_gauss_newton(lambda x: A @ x - 0.01, np.zeros(2), 0.0)
        np.testing.assert_allclose(fit.cov, fit.cov.T)
        self.assertGreater(np.linalg.eigvalsh(fit.cov).min(), 0.0)


class TestInformationFilter(unittest.TestCase):
    def test_sigma_shrinks_as_one_over_sqrt_n(self):
        f = FixedLagInformationFilter(lag=None)
        R = np.diag([1e-6, 1e-6, 1e-4])  # 1 mm
        sig = []
        for k in range(4):
            _, _, P = f.update([0.4, 0.1], 0.2, R)
            sig.append(f.sigma_xy_mm(P))
        self.assertAlmostEqual(sig[0], 1.0, places=6)
        self.assertAlmostEqual(sig[3], 0.5, places=6)
        self.assertTrue(all(a > b for a, b in zip(sig, sig[1:])))

    def test_matches_recursive_kalman_update(self):
        rng = np.random.default_rng(3)
        f = FixedLagInformationFilter(lag=None)
        x, P = None, None
        for _ in range(5):
            z = np.array([0.4, 0.1, 0.3]) + rng.normal(0, [1e-3, 1e-3, 1e-2])
            R = np.diag([1e-6, 2e-6, 1e-4])
            xy, yaw, Pf = f.update(z[:2], z[2], R)
            if x is None:
                x, P = z.copy(), R.copy()
            else:
                K = P @ np.linalg.inv(P + R)
                x = x + K @ (z - x)
                P = (np.eye(3) - K) @ P
            np.testing.assert_allclose(np.r_[xy, yaw], x, atol=1e-9)
            np.testing.assert_allclose(Pf, P, atol=1e-12)

    def test_yaw_wraparound(self):
        f = FixedLagInformationFilter(lag=None)
        R = np.diag([1e-6, 1e-6, 1e-4])
        f.update([0, 0], math.pi - 0.01, R)
        _, yaw, _ = f.update([0, 0], -math.pi + 0.01, R)
        self.assertAlmostEqual(abs(yaw), math.pi, places=6)

    def test_fixed_lag_drops_oldest_and_reset(self):
        f = FixedLagInformationFilter(lag=2)
        R = np.eye(3) * 1e-6
        for _ in range(5):
            f.update([0, 0], 0.0, R)
        self.assertEqual(f.n, 2)
        f.reset()
        self.assertEqual(f.n, 0)

    def test_rejects_nonfinite_cov(self):
        with self.assertRaises(ValueError):
            FixedLagInformationFilter().update([0, 0], 0.0, np.diag([np.inf] * 3))


class TestGateOnFilteredSigma(unittest.TestCase):
    def test_reobserve_shrinks_sigma_until_gate_passes(self):
        # Fake ops emulate the filter: sigma_n/sqrt(n). Budget 0.8 -> passes at n=2.
        obs = [Observation(True, 1.0 / math.sqrt(n), 0.1, n) for n in (1, 2)]
        ops = FakeOps(obs=obs)
        outcome, bb, _ = run_fixture_mission(ops, TreeConfig(max_sigma_mm=0.8))
        self.assertEqual(outcome, SUCCESS)
        self.assertEqual(ops.calls.count("observe"), 2)

    def test_extreme_noise_exhausts_three_reobserves_and_stops(self):
        obs = [Observation(True, 10.0 / math.sqrt(n), 0.1, n) for n in (1, 2, 3, 4, 5)]
        ops = FakeOps(obs=obs)
        outcome, _, _ = run_fixture_mission(ops, TreeConfig(max_sigma_mm=0.5, max_reobserve=3))
        self.assertEqual(outcome, SAFE_STOP)
        self.assertNotIn("grasp", ops.calls)
        self.assertEqual(ops.calls.count("localise"), 4)  # 1 initial + 3 reobserves


if __name__ == "__main__":
    unittest.main()
