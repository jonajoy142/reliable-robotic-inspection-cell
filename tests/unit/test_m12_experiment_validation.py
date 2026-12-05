"""Unit tests for M12.1 experiment validation: fault injection, seed equivalence, and metrics."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

_ROOT_DIR = Path(__file__).resolve().parents[2]
_SRC_DIR = _ROOT_DIR / "src"
_EXP_DIR = _ROOT_DIR / "experiments"
for _p in (_SRC_DIR, _EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from application import randomise_world_scene  # noqa: E402
from inspection import InspectionRecord, InspectionRunSummary, RecoveryAttempt  # noqa: E402
from manipulation import load_model, load_simulation_config  # noqa: E402
from perception.yolo_localisation import YOLOLocalisationResult  # noqa: E402
from recovery import (  # noqa: E402
    CombinedFaultScenario,
    PerceptionFaultConfig,
    PerceptionFaultType,
    apply_perception_fault,
)
from run_reliability_experiments import (  # noqa: E402
    BenchmarkCondition,
    aggregate_metrics,
    validate_experiment_integrity,
)


def _sample_detection(class_name: str, xyz: tuple[float, float, float]) -> YOLOLocalisationResult:
    mask = np.zeros((100, 100), dtype=bool)
    mask[30:60, 30:60] = True
    center = np.array(xyz, dtype=float)
    return YOLOLocalisationResult(
        class_name=class_name,
        confidence=0.92,
        mask=mask,
        pixel_count=900,
        valid_depth_count=900,
        estimated_surface_world_m=center.copy(),
        estimated_center_world_m=center,
        valid=True,
        reason="ok",
    )


class TestM12ExperimentValidation(unittest.TestCase):
    """Verify M12.1 experimental rigor checks."""

    def test_every_perception_fault_applies_on_attempt_zero_and_clears_when_transient(self) -> None:
        rgb = np.full((100, 100, 3), 180, dtype=np.uint8)
        rgb[35:55, 42:46] = 20  # High-contrast dark crack stripe for UNCERTAIN_CROP_BLUR check.

        for fault_type in (
            PerceptionFaultType.MISSED_DETECTION,
            PerceptionFaultType.LOCALISATION_OFFSET,
            PerceptionFaultType.FALSE_POSITIVE_BIN,
            PerceptionFaultType.UNCERTAIN_CROP_BLUR,
        ):
            base = [_sample_detection("block", (0.50, 0.00, 0.375))]
            cfg = PerceptionFaultConfig(fault_type=fault_type, target_index=0, transient=True)
            disturbed, out_rgb, applied0 = apply_perception_fault(base, rgb, cfg, observation_attempt=0)
            self.assertTrue(applied0, msg=f"{fault_type} failed to apply on attempt 0")

            if fault_type == PerceptionFaultType.MISSED_DETECTION:
                self.assertEqual(len(disturbed), 0)
            elif fault_type == PerceptionFaultType.LOCALISATION_OFFSET:
                assert disturbed[0].estimated_center_world_m is not None
                self.assertAlmostEqual(float(disturbed[0].estimated_center_world_m[1]), -0.070, places=3)
            elif fault_type == PerceptionFaultType.FALSE_POSITIVE_BIN:
                self.assertEqual(len(disturbed), 2)
                assert disturbed[0].estimated_center_world_m is not None
                self.assertAlmostEqual(float(disturbed[0].estimated_center_world_m[1]), 0.300, places=3)
            elif fault_type == PerceptionFaultType.UNCERTAIN_CROP_BLUR:
                self.assertFalse(np.array_equal(out_rgb, rgb))

            # Transient disturbance clears on retry attempt 1.
            clean_res, clean_rgb, applied1 = apply_perception_fault(base, rgb, cfg, observation_attempt=1)
            self.assertFalse(applied1)
            self.assertEqual(len(clean_res), 1)
            self.assertTrue(np.array_equal(clean_rgb, rgb))

    def test_seeded_world_randomisation_produces_identical_conditions(self) -> None:
        sim_cfg = load_simulation_config()
        m1, d1 = load_model(sim_cfg.model.path)
        m2, d2 = load_model(sim_cfg.model.path)

        map1 = randomise_world_scene(m1, d1, np.random.default_rng(47))
        map2 = randomise_world_scene(m2, d2, np.random.default_rng(47))

        self.assertEqual(map1, map2)
        np.testing.assert_allclose(d1.qpos, d2.qpos, atol=1e-12)
        np.testing.assert_allclose(m1.geom_pos, m2.geom_pos, atol=1e-12)
        np.testing.assert_allclose(m1.geom_rgba, m2.geom_rgba, atol=1e-12)

    def test_validation_catches_uninjected_fault_and_measures_recovery_precisely(self) -> None:
        cond = BenchmarkCondition(
            name="loc_check",
            description="test",
            object_name="part_block",
            randomise=True,
            expected_parts_per_trial=1,
            scenario=CombinedFaultScenario(name="loc_check"),
            expect_perception_fault=True,
        )
        base_ok = InspectionRunSummary(
            trial_name="b7",
            mode="baseline",
            seed=7,
            total_detected=1,
            rejected_detections=0,
            total_processed=1,
            succeeded=0,
            recovered=0,
            failed=1,
            uncertain_routed=0,
            total_time_s=2.0,
            records=(
                InspectionRecord(
                    part_id="raw_01_block",
                    yolo_class="block",
                    yolo_confidence=0.90,
                    detected_xyz_m=(0.50, 0.00, 0.375),
                    final_status="FAILED_SAFE_STOP",
                ),
            ),
            perception_faults_injected=1,
        )
        prop_ok = InspectionRunSummary(
            trial_name="p7",
            mode="proposed",
            seed=7,
            total_detected=1,
            rejected_detections=0,
            total_processed=1,
            succeeded=1,
            recovered=1,
            failed=0,
            uncertain_routed=0,
            total_time_s=4.5,
            records=(
                InspectionRecord(
                    part_id="det_01_block",
                    yolo_class="block",
                    yolo_confidence=0.90,
                    detected_xyz_m=(0.50, 0.00, 0.375),
                    inspection_decision="PASS",
                    destination_label="PASS",
                    grasp_verified=True,
                    placement_verified=True,
                    recovery_history=(
                        RecoveryAttempt(1, "GRASP_VERIFICATION", "empty", "reobserve", True, 1.0),
                    ),
                    final_status="RECOVERED_SUCCESS",
                ),
            ),
            perception_faults_injected=1,
            recovery_attempted_events=1,
            recovery_succeeded_events=1,
        )
        prop_fail_unrecovered = InspectionRunSummary(
            trial_name="p17",
            mode="proposed",
            seed=17,
            total_detected=1,
            rejected_detections=0,
            total_processed=1,
            succeeded=0,
            recovered=0,
            failed=1,
            uncertain_routed=0,
            total_time_s=5.0,
            records=(
                InspectionRecord(
                    part_id="det_01_block",
                    yolo_class="block",
                    yolo_confidence=0.90,
                    detected_xyz_m=(0.50, 0.00, 0.375),
                    recovery_history=(
                        RecoveryAttempt(1, "GRASP_VERIFICATION", "empty", "reobserve", False, 1.0),
                    ),
                    final_status="FAILED_SAFE_STOP",
                ),
            ),
            perception_faults_injected=1,
            recovery_attempted_events=1,
            recovery_succeeded_events=0,
        )
        base_17 = InspectionRunSummary(
            **{**base_ok.__dict__, "trial_name": "b17", "seed": 17}
        )

        rows = [
            aggregate_metrics(cond, "baseline", [base_ok, base_17]),
            aggregate_metrics(cond, "proposed", [prop_ok, prop_fail_unrecovered]),
        ]
        self.assertEqual(rows[1]["recovery_success_rate_pct"], 50.0)
        report = validate_experiment_integrity(
            (cond,),
            {("loc_check", "baseline"): [base_ok, base_17], ("loc_check", "proposed"): [prop_ok, prop_fail_unrecovered]},
            rows,
            (7, 17),
        )
        self.assertEqual(report["status"], "PASSED")

        # Missing fault injection must fail validation.
        bad_prop = InspectionRunSummary(**{**prop_ok.__dict__, "perception_faults_injected": 0})
        with self.assertRaises(AssertionError):
            validate_experiment_integrity(
                (cond,),
                {("loc_check", "baseline"): [base_ok, base_17], ("loc_check", "proposed"): [bad_prop, prop_fail_unrecovered]},
                rows,
                (7, 17),
            )


if __name__ == "__main__":
    unittest.main()
