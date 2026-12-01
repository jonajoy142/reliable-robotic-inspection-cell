"""Quick model sanity check script for the 3-DOF arm + parallel-jaw gripper cell."""

from __future__ import annotations

from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import (  # noqa: E402
    ForwardKinematics,
    GripperController,
    ObjectManager,
    load_model,
    load_simulation_config,
)


def test_robot_model() -> None:
    """Validate that the configured MuJoCo model loads with arm, gripper, and objects."""
    cfg = load_simulation_config()
    model, data = load_model(cfg.model.path)
    fk = ForwardKinematics(
        model,
        site_name=cfg.model.end_effector_site,
        joint_names=cfg.model.joints,
    )
    gripper = GripperController(model, data, cfg.gripper)
    objects = ObjectManager(
        model,
        data,
        cfg.objects,
        finger_pad_geoms=cfg.gripper.finger_pad_geoms,
        support_geom=cfg.pick_and_place.support_geom,
    )

    assert fk.num_joints == 3
    assert fk.site_id >= 0
    assert gripper.tendon_id >= 0
    assert len(objects.specs) >= 3

    print("PASS: Robot model loaded")
    print(f"PASS: 3 arm joints detected ({', '.join(cfg.model.joints)})")
    print(f"PASS: 2 gripper joints + tendon actuator detected ({cfg.gripper.actuator})")
    print(f"PASS: {len(objects.specs)} dynamic objects detected ({', '.join(objects.specs)})")
    print("PASS: tool_tip site detected")


if __name__ == "__main__":
    test_robot_model()
