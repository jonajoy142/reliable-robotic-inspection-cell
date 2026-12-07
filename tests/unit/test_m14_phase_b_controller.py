"""Regression tests for M14 Phase B integral trim and Cartesian settling controller."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

_ROOT_DIR = Path(__file__).resolve().parents[2]
_SRC_DIR = _ROOT_DIR / "src"
for _p in (_SRC_DIR, _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from application import FixtureTaskCell  # noqa: E402
from manipulation import (  # noqa: E402
    ControllerConfig,
    desired_vertical_gripper_rotation,
)
from perception import set_body_free_pose  # noqa: E402


class TestM14PhaseBControllerPrecision(unittest.TestCase):
    """Verify M14 Phase B integral bias trim, 3-DOF baseline preservation, and artifacts."""

    def test_fixture_cell_preserves_3dof_controller_and_configures_6dof_trim(self) -> None:
        cell_3 = FixtureTaskCell(arm_type="3dof")
        cell_6 = FixtureTaskCell(arm_type="6dof")
        self.assertEqual(cell_3.controller.config.integral_trim_gain_s_inv, 0.0)
        self.assertEqual(cell_3.controller.config.position_tolerance_rad, 0.005)
        self.assertIsNone(cell_3.controller.config.cartesian_tolerance_m)

        self.assertEqual(cell_6.controller.config.integral_trim_gain_s_inv, 3.0)
        self.assertEqual(cell_6.controller.config.position_tolerance_rad, 0.0005)
        self.assertEqual(cell_6.controller.config.cartesian_tolerance_m, 0.00015)

    def test_integral_trim_eliminates_payload_gravity_sag_where_tight_tol_alone_fails(self) -> None:
        cell = FixtureTaskCell(arm_type="6dof", use_precision_controller=False)
        target_xyz = np.array([0.480, 0.240, 0.450], dtype=float)
        ik_res = cell._ik_6dof.solve(target_xyz, desired_vertical_gripper_rotation(0.0))  # noqa: SLF001
        self.assertTrue(ik_res.converged)
        q_target = ik_res.joint_angles_rad
        ee_target = cell.fk.evaluate(q_target)

        def _setup_loaded_state() -> None:
            mujoco.mj_resetData(cell.model, cell.data)
            q_start = q_target.copy()
            q_start[1] -= 0.08
            q_start[2] += 0.08
            cell.controller.set_configuration_rad(q_start)
            cell.gripper.set_configuration_width_m(0.044)
            ee_now = cell.fk.compute_ee_position(cell.data)
            set_body_free_pose(cell.model, cell.data, "machined_bracket", ee_now - np.array([0.0, 0.0, 0.012]), 0.0)
            mujoco.mj_forward(cell.model, cell.data)
            cell.gripper.close(duration_s=0.15)
            mujoco.mj_forward(cell.model, cell.data)

        # 1. Tight tolerance WITHOUT integral trim stalls on static payload sag.
        _setup_loaded_state()
        cell.controller.config = ControllerConfig(
            default_step_duration_s=0.4,
            position_tolerance_rad=0.0005,
            velocity_tolerance_rad_s=0.002,
            max_settle_steps=400,
            integral_trim_gain_s_inv=0.0,
            cartesian_tolerance_m=0.00015,
        )
        res_no_trim = cell.controller.move_to_rad(q_target, duration_s=0.3)
        self.assertFalse(res_no_trim.success)
        ee_no_trim = cell.fk.compute_ee_position(cell.data)
        err_no_trim_mm = float(np.linalg.norm(ee_no_trim - ee_target) * 1000.0)

        # 2. Integral trim ki=3.0 converges cleanly within 0.0005 rad and <= 0.15 mm Cartesian tolerance.
        _setup_loaded_state()
        cell.controller.config = ControllerConfig(
            default_step_duration_s=0.4,
            position_tolerance_rad=0.0005,
            velocity_tolerance_rad_s=0.002,
            max_settle_steps=1500,
            integral_trim_gain_s_inv=3.0,
            max_integral_trim_rad=0.03,
            cartesian_tolerance_m=0.00015,
        )
        res_trim = cell.controller.move_to_rad(q_target, duration_s=0.3)
        self.assertTrue(res_trim.success, res_trim.reason)
        ee_trim = cell.fk.compute_ee_position(cell.data)
        err_trim_mm = float(np.linalg.norm(ee_trim - ee_target) * 1000.0)
        self.assertLess(err_trim_mm, 0.15)
        self.assertLess(err_trim_mm, 0.25 * err_no_trim_mm)

    def test_phase_b_benchmark_artifact_preserves_baselines_and_cuts_ctrl_error(self) -> None:
        m13 = json.loads((_ROOT_DIR / "benchmarks" / "m13_fixture_results.json").read_text(encoding="utf-8"))
        pa = json.loads((_ROOT_DIR / "benchmarks" / "m14_phase_a_results.json").read_text(encoding="utf-8"))
        pb = json.loads((_ROOT_DIR / "benchmarks" / "m14_phase_b_results.json").read_text(encoding="utf-8"))

        self.assertTrue(pb["preserved_3dof_baseline"])
        self.assertEqual(len(pb["trials"]), 40)

        m13_3dof = {(t["condition"], int(t["seed"])): t for t in m13["trials"] if t["arm_type"] == "3dof"}
        for t in pb["trials"]:
            if t["arm_type"] == "3dof":
                ref = m13_3dof[(t["condition"], int(t["seed"]))]
                self.assertAlmostEqual(t["final_xy_mm"], ref["placement"]["xy_error_mm"], places=3)

        pa_sum = {(s["arm_type"], s["condition"]): s for s in pa["summary"]}
        pb_sum = {(s["arm_type"], s["condition"]): s for s in pb["summary"]}
        for cond in ("aligned_yaw", "randomised_yaw"):
            self.assertLess(pb_sum[("6dof", cond)]["components"]["place_ctrl"]["xy_mag_mm"]["mean"], 0.10)
            self.assertLess(pb_sum[("6dof", cond)]["components"]["place_ctrl"]["xy_mag_mm"]["max"], 0.15)
            self.assertLess(
                pb_sum[("6dof", cond)]["final_xy_mm"]["mean"],
                pa_sum[("6dof", cond)]["final_xy_mm"]["mean"],
            )


if __name__ == "__main__":
    unittest.main()
