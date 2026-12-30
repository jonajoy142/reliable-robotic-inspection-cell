"""Integration tests for M11 perception/manipulation fault injection and bounded recovery."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from application import DEFAULT_YOLO_WEIGHTS, ReliableInspectionRunner  # noqa: E402
from manipulation import FaultConfig, FaultType  # noqa: E402
from recovery import (  # noqa: E402
    CombinedFaultScenario,
    PerceptionFaultConfig,
    PerceptionFaultType,
    RecoveryPolicy,
)


@unittest.skipUnless(DEFAULT_YOLO_WEIGHTS.exists(), "YOLO weights not present")
class TestM11FaultRecovery(unittest.TestCase):
    """End-to-end M11 checks comparing baseline vs bounded recovery."""

    runner: ReliableInspectionRunner

    @classmethod
    def setUpClass(cls) -> None:
        cls.runner = ReliableInspectionRunner()

    def test_false_positive_in_bin_rejected_in_proposed_mode(self) -> None:
        scenario = CombinedFaultScenario(
            name="false_positive_bin",
            perception_fault=PerceptionFaultConfig(
                fault_type=PerceptionFaultType.FALSE_POSITIVE_BIN,
                transient=True,
                false_positive_xy_m=(0.45, 0.30),
            ),
        )
        base = self.runner.run_trial(
            trial_name="fp_base",
            mode="baseline",
            object_name="part_cylinder",
            fault_scenario=scenario,
        )
        prop = self.runner.run_trial(
            trial_name="fp_prop",
            mode="proposed",
            object_name="part_cylinder",
            fault_scenario=scenario,
        )
        self.assertEqual(base.rejected_detections, 0)
        self.assertGreaterEqual(base.failed, 1)
        self.assertGreaterEqual(prop.rejected_detections, 1)
        self.assertEqual(prop.succeeded, 1)
        self.assertEqual(prop.failed, 0)

    def test_transient_missed_detection_recovered_by_reobserve(self) -> None:
        scenario = CombinedFaultScenario(
            name="missed_detection",
            perception_fault=PerceptionFaultConfig(
                fault_type=PerceptionFaultType.MISSED_DETECTION,
                target_index=0,
                transient=True,
            ),
        )
        base = self.runner.run_trial(
            trial_name="miss_det_base",
            mode="baseline",
            randomise=True,
            seed=7,
            fault_scenario=scenario,
        )
        prop = self.runner.run_trial(
            trial_name="miss_det_prop",
            mode="proposed",
            randomise=True,
            seed=7,
            fault_scenario=scenario,
        )
        self.assertEqual(base.total_processed, 5)
        self.assertEqual(prop.total_processed, 6)
        self.assertEqual(prop.succeeded, 6)
        self.assertEqual(prop.failed, 0)

    def test_transient_localisation_offset_recovers_via_grasp_verifier(self) -> None:
        scenario = CombinedFaultScenario(
            name="localisation_offset",
            perception_fault=PerceptionFaultConfig(
                fault_type=PerceptionFaultType.LOCALISATION_OFFSET,
                target_index=-1,
                xy_offset_m=(0.0, -0.07),
                transient=True,
            ),
        )
        base = self.runner.run_trial(
            trial_name="loc_base",
            mode="baseline",
            object_name="part_block",
            fault_scenario=scenario,
        )
        prop = self.runner.run_trial(
            trial_name="loc_prop",
            mode="proposed",
            object_name="part_block",
            fault_scenario=scenario,
        )
        self.assertEqual(base.failed, 1)
        self.assertFalse(base.records[0].grasp_verified)
        self.assertEqual(prop.succeeded, 1)
        self.assertEqual(prop.recovered, 1)
        self.assertEqual(prop.records[0].final_status, "RECOVERED_SUCCESS")
        self.assertEqual(len(prop.records[0].recovery_history), 1)
        self.assertTrue(prop.records[0].recovery_history[0].recovered)

    def test_transient_manipulation_slip_recovers(self) -> None:
        scenario = CombinedFaultScenario(
            name="low_friction_slip",
            manipulation_fault=FaultConfig(fault_type=FaultType.LOW_FRICTION_SLIP),
            transient_manipulation_fault=True,
        )
        base = self.runner.run_trial(
            trial_name="slip_base",
            mode="baseline",
            object_name="part_block",
            fault_scenario=scenario,
        )
        prop = self.runner.run_trial(
            trial_name="slip_prop",
            mode="proposed",
            object_name="part_block",
            fault_scenario=scenario,
        )
        self.assertEqual(base.failed, 1)
        self.assertEqual(prop.succeeded, 1)
        self.assertEqual(prop.recovered, 1)
        self.assertEqual(prop.records[0].final_status, "RECOVERED_SUCCESS")

    def test_persistent_fault_exhausts_bounded_retries_and_safe_stops(self) -> None:
        scenario = CombinedFaultScenario(
            name="persistent_missed_grasp",
            manipulation_fault=FaultConfig(fault_type=FaultType.MISSED_GRASP),
            transient_manipulation_fault=False,
        )
        prop = self.runner.run_trial(
            trial_name="safe_stop",
            mode="proposed",
            object_name="part_block",
            fault_scenario=scenario,
            policy=RecoveryPolicy(
                max_pick_retries=2,
                max_reobserve_attempts=0,
                stop_cell_on_exhausted_part=True,
            ),
        )
        self.assertEqual(prop.failed, 1)
        self.assertEqual(prop.succeeded, 0)
        rec = prop.records[0]
        self.assertEqual(rec.final_status, "FAILED_SAFE_STOP")
        self.assertEqual(len(rec.recovery_history), 2)
        self.assertTrue(all(not r.recovered for r in rec.recovery_history))

    def test_uncertain_crop_never_marked_as_pass(self) -> None:
        scenario = CombinedFaultScenario(
            name="uncertain_blur",
            perception_fault=PerceptionFaultConfig(
                fault_type=PerceptionFaultType.UNCERTAIN_CROP_BLUR,
                target_index=-1,
                transient=True,
            ),
        )
        res = self.runner.run_trial(
            trial_name="uncertain_check",
            mode="proposed",
            object_name="part_block",
            fault_scenario=scenario,
        )
        self.assertEqual(len(res.records), 1)
        rec = res.records[0]
        self.assertEqual(rec.inspection_decision, "UNCERTAIN")
        self.assertEqual(rec.destination_label, "UNCERTAIN")
        self.assertEqual(res.uncertain_routed, 1)


if __name__ == "__main__":
    unittest.main()
