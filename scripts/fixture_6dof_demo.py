"""Interactive MuJoCo viewer demo for M13 6-DOF vs. 3-DOF precision fixture placement."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import mujoco
import mujoco.viewer

_ROOT_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _ROOT_DIR / "src"
for _p in (_SRC_DIR, _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from application import FixtureTaskCell, FixtureTrialResult, sample_bracket_pose  # noqa: E402


def _print_result(res: FixtureTrialResult) -> None:
    print("\n========== M13 FIXTURE PLACEMENT RESULT ==========")
    print(f"Arm:                 {res.arm_type} | Condition: {res.condition} | Seed: {res.seed}")
    print(f"Initial bracket:     ({res.initial_bracket_xyz_m[0]:.3f}, {res.initial_bracket_xyz_m[1]:.3f}) m, yaw={res.initial_bracket_yaw_deg:.1f} deg")
    if res.perception_xy_error_mm is not None and res.perception_yaw_error_deg is not None:
        print(f"RGB-D localiser err: {res.perception_xy_error_mm:.2f} mm, {res.perception_yaw_error_deg:.2f} deg")
    print(f"Executed:            {res.executed}" + (f" ({res.abort_reason})" if res.abort_reason else ""))
    if res.placement is not None:
        pl = res.placement
        print(f"Fixture XY error:    {pl.xy_error_mm:.2f} mm")
        print(f"Fixture Yaw error:   {pl.signed_yaw_error_deg:.2f} deg (tilt={pl.tilt_error_deg:.2f} deg)")
        print(f"Pass 5.0 / 2.0 mm:   {pl.clearance_pass['5.0mm']} / {pl.clearance_pass['2.0mm']}")
    print("==================================================\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive M13 fixture pick-and-place viewer")
    parser.add_argument("--arm", choices=("6dof", "3dof"), default="6dof")
    parser.add_argument("--condition", choices=("randomised_yaw", "aligned_yaw"), default="randomised_yaw")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    cell = FixtureTaskCell(arm_type=args.arm)
    fix_xy = tuple(float(v) for v in cell.fixture_cfg["center_xy_m"])
    fix_yaw = float(cell.fixture_cfg["yaw_deg"])
    b_xy, b_yaw = sample_bracket_pose(args.condition, args.seed, fixture_xy_m=fix_xy, fixture_yaw_deg=fix_yaw)

    if args.headless:
        res = cell.run_trial(
            bracket_xy_m=b_xy,
            bracket_yaw_deg=b_yaw,
            fixture_yaw_deg=fix_yaw,
            condition=args.condition,
            seed=args.seed,
        )
        _print_result(res)
        return

    cell.reset_scene(bracket_xy_m=b_xy, bracket_yaw_deg=b_yaw, fixture_yaw_deg=fix_yaw)
    with mujoco.viewer.launch_passive(cell.model, cell.data) as viewer:
        viewer.cam.lookat[:] = [0.42, 0.05, 0.36]
        viewer.cam.distance = 1.25
        viewer.cam.elevation = -34.0
        viewer.cam.azimuth = 132.0
        viewer.sync()
        time.sleep(0.4)

        res = cell.run_trial(
            bracket_xy_m=b_xy,
            bracket_yaw_deg=b_yaw,
            fixture_yaw_deg=fix_yaw,
            condition=args.condition,
            seed=args.seed,
            viewer=viewer,
            realtime=True,
        )
        _print_result(res)
        while viewer.is_running():
            mujoco.mj_step(cell.model, cell.data)
            viewer.sync()
            time.sleep(float(cell.model.opt.timestep))


if __name__ == "__main__":
    main()
