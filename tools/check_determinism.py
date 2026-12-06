"""Measure repeat-seed determinism across MuJoCo physics, RGB-D rendering, YOLO/mps, and CrackCNN."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np

_ROOT_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _ROOT_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from application import ReliableInspectionRunner, randomise_world_scene  # noqa: E402
from manipulation import RobotController, GripperController, ForwardKinematics, load_model, load_simulation_config  # noqa: E402
from perception import RGBDCamera, load_perception_config  # noqa: E402
from perception.crack_inspector import extract_component_crop  # noqa: E402
from recovery import CombinedFaultScenario, PerceptionFaultConfig, PerceptionFaultType  # noqa: E402


def check_perception_repeatability(seeds: tuple[int, ...] = (7, 47, 57)) -> None:
    sim_cfg = load_simulation_config()
    perc_cfg = load_perception_config()
    runner = ReliableInspectionRunner()
    observe_rad = np.radians(perc_cfg.observe_arm_angles_deg)

    print("=== Stage-by-Stage Perception Repeatability (Repeat A vs Repeat B) ===")
    for sd in seeds:
        states = []
        for rep in range(2):
            model, data = load_model(sim_cfg.model.path)
            fk = ForwardKinematics(model, sim_cfg.model.end_effector_site, sim_cfg.model.joints)
            arm = RobotController(model, data, fk, sim_cfg.model.actuators, sim_cfg.controller)
            grip = GripperController(model, data, sim_cfg.gripper)
            arm.set_configuration_deg(sim_cfg.simulation.initial_angles_deg)
            grip.set_configuration_width_m(sim_cfg.gripper.open_width_m)
            randomise_world_scene(model, data, np.random.default_rng(sd))
            init_qpos = data.qpos.copy()
            arm.move_to_rad(observe_rad, duration_s=0.9, abort_on_collision=False)
            for _ in range(25):
                import mujoco
                mujoco.mj_step(model, data)
            with RGBDCamera(model, perc_cfg) as cam:
                frame = cam.capture_rgbd(data, include_segmentation=False)
            dets = sorted(
                [d for d in runner.localiser.localise(frame) if d.valid and d.estimated_center_world_m is not None],
                key=lambda r: (float(r.estimated_center_world_m[0]), float(r.estimated_center_world_m[1])),
            )
            probs = [runner.inspector.inspect(extract_component_crop(frame.rgb, d.mask, padding_scale=1.5)).crack_probability for d in dets]
            states.append((init_qpos, frame.rgb, frame.depth_m, dets, probs))

        (q0, rgb0, dep0, det0, pr0), (q1, rgb1, dep1, det1, pr1) = states
        q_diff = float(np.max(np.abs(q0 - q1)))
        rgb_diff = int(np.max(np.abs(rgb0.astype(np.int16) - rgb1.astype(np.int16))))
        dep_diff = float(np.nanmax(np.abs(dep0 - dep1)))
        xyz_diffs = [
            float(np.linalg.norm(a.estimated_center_world_m - b.estimated_center_world_m))
            for a, b in zip(det0, det1)
        ]
        mask_diffs = [int(np.count_nonzero(a.mask ^ b.mask)) for a, b in zip(det0, det1)]
        prob_diffs = [abs(float(a) - float(b)) for a, b in zip(pr0, pr1)]
        print(
            f"seed={sd:2d} | max_qpos_diff={q_diff:.1e} | max_rgb_diff={rgb_diff} | max_depth_diff={dep_diff:.1e} m | "
            f"n_det=({len(det0)},{len(det1)}) | max_xyz_diff={max(xyz_diffs or [0.0]):.6f} m | "
            f"max_mask_xor={max(mask_diffs or [0])} px | max_cnn_diff={max(prob_diffs or [0.0]):.6f}"
        )


def check_full_trial_repeatability() -> None:
    runner = ReliableInspectionRunner()
    fp_scenario = CombinedFaultScenario(
        name="false_positive_bin",
        perception_fault=PerceptionFaultConfig(
            fault_type=PerceptionFaultType.FALSE_POSITIVE_BIN,
            transient=True,
            false_positive_xy_m=(0.45, 0.305),
        ),
    )
    print("\n=== Full Closed-Loop Trial Repeatability (2 identical runs per seed) ===")
    for name, sc, mode, seeds in [
        ("nominal_randomised", CombinedFaultScenario(name="nominal"), "proposed", (7, 57)),
        ("false_positive_bin", fp_scenario, "baseline", (7, 47)),
    ]:
        for sd in seeds:
            r1 = runner.run_trial(trial_name=f"{name}_{mode}_r1", mode=mode, randomise=True, seed=sd, fault_scenario=sc)
            r2 = runner.run_trial(trial_name=f"{name}_{mode}_r2", mode=mode, randomise=True, seed=sd, fault_scenario=sc)
            xyz1 = [rec.detected_xyz_m for rec in r1.records]
            xyz2 = [rec.detected_xyz_m for rec in r2.records]
            max_xyz = max(
                float(np.linalg.norm(np.array(a) - np.array(b)))
                for a, b in zip(xyz1, xyz2)
            )
            st1 = [rec.final_status for rec in r1.records]
            st2 = [rec.final_status for rec in r2.records]
            print(
                f"{name:20s} {mode:8s} seed={sd:2d} | ok=({r1.succeeded}/{r1.total_processed}, {r2.succeeded}/{r2.total_processed}) | "
                f"same_statuses={st1 == st2} | max_det_xyz_diff={max_xyz:.6f} m"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify MuJoCo + YOLO/mps repeatability across identical seeds.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 47, 57])
    args = parser.parse_args()
    check_perception_repeatability(tuple(args.seeds))
    check_full_trial_repeatability()


if __name__ == "__main__":
    main()
