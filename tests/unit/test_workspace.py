"""Unit tests for 3-DOF workspace sampling, classification, and CSV export."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
import tempfile
import unittest

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import (  # noqa: E402
    CollisionChecker,
    ForwardKinematics,
    WorkspaceAnalyzer,
    load_model,
    load_simulation_config,
)


class TestWorkspaceAnalyzer(unittest.TestCase):
    """Verify 3D workspace classification distinguishes geometric vs safe poses."""

    def setUp(self) -> None:
        self.cfg = load_simulation_config()
        self.model, _ = load_model(self.cfg.model.path)
        self.fk = ForwardKinematics(
            self.model,
            site_name=self.cfg.model.end_effector_site,
            joint_names=self.cfg.model.joints,
        )
        self.checker = CollisionChecker.from_config(
            self.model, self.cfg.collision, kinematics=self.fk
        )
        self.analyzer = WorkspaceAnalyzer.from_config(
            self.fk, self.checker, self.cfg.workspace
        )

    def test_3d_workspace_covers_positive_and_negative_y_and_separates_collisions(self) -> None:
        samples = self.analyzer.sample_grid(step_deg=30.0)
        summary = self.analyzer.summarize(samples)

        self.assertGreater(summary.total_samples, 0)
        self.assertGreater(summary.valid_and_collision_free_count, 0)
        self.assertGreater(
            summary.in_task_workspace_count,
            summary.valid_and_collision_free_count,
        )
        self.assertIsNotNone(summary.valid_y_range_m)
        assert summary.valid_y_range_m is not None
        self.assertLess(summary.valid_y_range_m[0], -0.20)
        self.assertGreater(summary.valid_y_range_m[1], 0.20)

    def test_csv_export_contains_three_joints_and_xyz(self) -> None:
        samples = self.analyzer.sample_grid(step_deg=60.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "workspace_3d.csv"
            written = self.analyzer.export_csv(samples, out_path)
            self.assertTrue(written.is_file())
            with written.open("r", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(len(rows), len(samples) + 1)
            for col in ("base_yaw_deg", "shoulder_deg", "elbow_deg", "x_m", "y_m", "z_m", "valid_safe_workspace"):
                self.assertIn(col, rows[0])


if __name__ == "__main__":
    unittest.main()
