"""Unit tests for M10 detection validation, inspection records, and safety policies."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from inspection import (  # noqa: E402
    DetectionValidator,
    InspectionRecord,
    InspectionRunSummary,
    RecoveryAttempt,
)
from manipulation.config import WorkspaceBounds  # noqa: E402
from perception.yolo_localisation import YOLOLocalisationResult  # noqa: E402
from verification import (  # noqa: E402
    allocate_bin_slot,
    enforce_inspection_safety_policy,
    resolve_sort_destination,
)


def _fake_result(
    class_name: str,
    conf: float,
    xyz: tuple[float, float, float] | None,
    box: tuple[int, int, int, int] = (20, 40, 20, 40),
    valid: bool = True,
    reason: str = "ok",
) -> YOLOLocalisationResult:
    mask = np.zeros((100, 100), dtype=bool)
    mask[box[0] : box[1], box[2] : box[3]] = True
    center = np.array(xyz, dtype=float) if xyz is not None else None
    return YOLOLocalisationResult(
        class_name=class_name,
        confidence=conf,
        mask=mask,
        pixel_count=int(np.count_nonzero(mask)),
        valid_depth_count=int(np.count_nonzero(mask)),
        estimated_surface_world_m=center,
        estimated_center_world_m=center,
        valid=valid,
        reason=reason,
    )


class TestM10ValidationAndRecords(unittest.TestCase):
    """Validate camera-only filtering, safety policies, and audit records."""

    def setUp(self) -> None:
        self.bounds = WorkspaceBounds(
            x_min=0.15, x_max=0.95, y_min=-0.40, y_max=0.40, z_min=0.36, z_max=1.20
        )
        self.validator = DetectionValidator(workspace_bounds=self.bounds)

    def test_validator_filters_bins_duplicates_low_conf_and_bounds(self) -> None:
        detections = [
            _fake_result("block", 0.92, (0.52, 0.04, 0.375), box=(10, 30, 10, 30)),
            # Overlapping duplicate of the same block (lower confidence)
            _fake_result("block", 0.70, (0.53, 0.04, 0.375), box=(11, 31, 11, 31)),
            # False positive inside defect_bin
            _fake_result("block", 0.88, (0.45, 0.30, 0.375), box=(60, 80, 10, 30)),
            # Low confidence detection
            _fake_result("cylinder", 0.15, (0.40, -0.15, 0.380), box=(60, 80, 60, 80)),
            # Out-of-table height anomaly
            _fake_result("small_block", 0.90, (0.46, -0.05, 0.550), box=(40, 55, 60, 75)),
            # Clean valid cylinder
            _fake_result("cylinder", 0.91, (0.58, -0.18, 0.380), box=(70, 90, 70, 90)),
        ]

        report = self.validator.validate(detections)
        self.assertEqual(len(report.accepted), 2)
        self.assertEqual(len(report.rejected), 4)
        self.assertEqual(report.accepted[0].vision_id, "det_01_block")
        self.assertEqual(report.accepted[1].vision_id, "det_02_cylinder")
        reasons = " | ".join(r.reason for r in report.rejected)
        self.assertIn("Duplicate", reasons)
        self.assertIn("exclusion zone", reasons)
        self.assertIn("below threshold", reasons)
        self.assertIn("inconsistent", reasons)

    def test_uncertain_never_routes_to_pass(self) -> None:
        self.assertEqual(
            enforce_inspection_safety_policy("UNCERTAIN", 0.65, 0.35),
            "UNCERTAIN",
        )
        # Even if caller passes PASS with weak confidence (<0.70), policy downgrades to UNCERTAIN.
        self.assertEqual(
            enforce_inspection_safety_policy("PASS", 0.65, 0.35),
            "UNCERTAIN",
        )
        self.assertEqual(
            enforce_inspection_safety_policy("UNCERTAIN", 0.25, 0.75),
            "DEFECT",
        )
        bin_name, _ = resolve_sort_destination("UNCERTAIN")
        self.assertEqual(bin_name, "uncertain_bin")
        unknown_bin, _ = resolve_sort_destination("UNKNOWN")
        self.assertEqual(unknown_bin, "uncertain_bin")

        counts = {"PASS": 0, "DEFECT": 0, "UNCERTAIN": 0}
        b1, xy1 = allocate_bin_slot("PASS", counts)
        b2, xy2 = allocate_bin_slot("PASS", counts)
        self.assertEqual(b1, "pass_bin")
        self.assertEqual(b2, "pass_bin")
        self.assertNotEqual(xy1, xy2)

    def test_inspection_record_exports_json_and_csv(self) -> None:
        rec = InspectionRecord(
            part_id="det_01_block",
            sim_body_name="part_block",
            yolo_class="block",
            yolo_confidence=0.94,
            detected_xyz_m=(0.52, 0.05, 0.375),
            localisation_error_m=0.0021,
            normal_probability=0.01,
            crack_probability=0.99,
            inspection_decision="DEFECT",
            destination_label="DEFECT",
            destination_xy=(0.45, 0.362),
            grasp_verified=True,
            grasp_state="OBJECT_GRASPED",
            grasp_evidence="opposing pads active",
            placement_verified=True,
            placement_outcome="PLACEMENT_SUCCESS",
            placement_evidence="settled in defect_bin",
            recovery_history=(
                RecoveryAttempt(
                    attempt_number=1,
                    trigger_stage="GRASP_VERIFICATION",
                    trigger_reason="GRIPPER_CLOSED_EMPTY",
                    action_taken="reobserve_and_retry_pick",
                    recovered=True,
                    duration_s=1.2,
                ),
            ),
            final_status="RECOVERED_SUCCESS",
            execution_time_s=3.4,
        )
        summary = InspectionRunSummary(
            trial_name="unit_test",
            mode="proposed",
            seed=42,
            total_detected=1,
            rejected_detections=0,
            total_processed=1,
            succeeded=1,
            recovered=1,
            failed=0,
            uncertain_routed=0,
            total_time_s=3.4,
            records=(rec,),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = summary.save_json(Path(tmpdir) / "summary.json")
            csv_path = summary.save_records_csv(Path(tmpdir) / "records.csv")
            self.assertIn("RECOVERED_SUCCESS", json_path.read_text(encoding="utf-8"))
            csv_text = csv_path.read_text(encoding="utf-8")
            self.assertIn("det_01_block", csv_text)
            self.assertIn("PLACEMENT_SUCCESS", csv_text)


if __name__ == "__main__":
    unittest.main()
