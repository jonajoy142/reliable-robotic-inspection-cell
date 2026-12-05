"""Unit tests for Milestone 5 configuration loading, model topology, and joint order."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import mujoco

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import (  # noqa: E402
    ForwardKinematics,
    GripperController,
    ObjectManager,
    load_model,
    load_simulation_config,
)


class TestModelAndConfig(unittest.TestCase):
    """Verify XML loading, arm + gripper + object entities, and site lookup."""

    def test_load_simulation_config(self) -> None:
        cfg = load_simulation_config()
        self.assertTrue(cfg.model.path.is_file())
        self.assertEqual(cfg.model.end_effector_site, "tool_tip")
        self.assertEqual(
            cfg.model.joints,
            ("base_yaw_joint", "shoulder_joint", "elbow_joint"),
        )
        self.assertEqual(
            cfg.model.actuators,
            ("base_yaw_motor", "shoulder_motor", "elbow_motor"),
        )
        self.assertEqual(cfg.gripper.actuator, "gripper_motor")
        self.assertGreaterEqual(len(cfg.objects), 3)

    def test_xml_model_arm_gripper_and_object_topology(self) -> None:
        cfg = load_simulation_config()
        model, data = load_model(cfg.model.path)
        # 3 arm joints + 2 gripper slide joints + 6 dynamic object freejoints = 11 joints
        self.assertEqual(model.njnt, 11)
        # 3 arm motors + 1 gripper tendon motor = 4 actuators
        self.assertEqual(model.nu, 4)
        self.assertGreaterEqual(model.nbody, 10)

        compiled_names = tuple(
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
            for i in range(model.njnt)
        )
        self.assertEqual(
            compiled_names[:5],
            (
                "base_yaw_joint",
                "shoulder_joint",
                "elbow_joint",
                "left_finger_joint",
                "right_finger_joint",
            ),
        )

        fk = ForwardKinematics(
            model,
            site_name=cfg.model.end_effector_site,
            joint_names=cfg.model.joints,
        )
        self.assertEqual(fk.qpos_adrs.tolist(), [0, 1, 2])
        gripper = GripperController(model, data, cfg.gripper)
        self.assertEqual(gripper.qpos_adrs, [3, 4])
        objects = ObjectManager(model, data, cfg.objects)
        self.assertEqual(len(objects.specs), 6)

    def test_end_effector_site_lookup(self) -> None:
        cfg = load_simulation_config()
        model, _ = load_model(cfg.model.path)
        fk = ForwardKinematics(
            model,
            site_name=cfg.model.end_effector_site,
            joint_names=cfg.model.joints,
        )
        self.assertGreaterEqual(fk.site_id, 0)

    def test_missing_site_raises_value_error(self) -> None:
        model, _ = load_model()
        with self.assertRaises(ValueError):
            ForwardKinematics(model, site_name="nonexistent_site")

    def test_missing_model_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_model("simulation/models/does_not_exist.xml")


if __name__ == "__main__":
    unittest.main()
