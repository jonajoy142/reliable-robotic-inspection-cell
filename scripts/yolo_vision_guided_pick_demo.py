"""YOLO-based RGB-D vision-guided inspection, verification, and sorting demo."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
import time

import mujoco
import mujoco.viewer

_ROOT_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _ROOT_DIR / "src"

if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from application import OBJECT_TO_CLASS, ReliableInspectionRunner  # noqa: E402
from inspection import InspectionRunSummary  # noqa: E402

logger = logging.getLogger(__name__)


def log_summary(summary: InspectionRunSummary) -> None:
    """Print per-part inspection records and trial-level metrics."""
    for rec in summary.records:
        print("\n========== INSPECTION RECORD ==========")
        print(f"Part ID:             {rec.part_id} (sim={rec.sim_body_name})")
        print(f"YOLO class / conf:   {rec.yolo_class} ({rec.yolo_confidence:.3f})")
        print(
            f"Detected XYZ (m):    [{rec.detected_xyz_m[0]:.4f}, {rec.detected_xyz_m[1]:.4f}, {rec.detected_xyz_m[2]:.4f}]"
        )
        if rec.normal_probability is not None and rec.crack_probability is not None:
            print(
                f"CNN Normal / Crack:  {rec.normal_probability:.4f} / {rec.crack_probability:.4f}"
            )
        print(f"Decision -> Bin:     {rec.inspection_decision} -> {rec.destination_label} {rec.destination_xy}")
        print(f"Grasp verified:      {rec.grasp_verified} ({rec.grasp_state})")
        print(f"Placement verified:  {rec.placement_verified} ({rec.placement_outcome})")
        print(f"Recovery attempts:   {len(rec.recovery_history)} | Status: {rec.final_status}")
        if rec.failure_reason:
            print(f"Failure reason:      {rec.failure_reason}")
        print("=======================================")

    logger.info(
        "Mode=%s | Detected=%d | Rejected=%d | Processed=%d | Succeeded=%d | Recovered=%d | Failed=%d | Time=%.2fs",
        summary.mode,
        summary.total_detected,
        summary.rejected_detections,
        summary.total_processed,
        summary.succeeded,
        summary.recovered,
        summary.failed,
        summary.total_time_s,
    )


def run_yolo_vision_guided_pick(
    object_name: str | None = None,
    destination_xy: tuple[float, float] | None = None,
    headless: bool = False,
    randomise: bool = False,
    seed: int | None = None,
    mode: str = "proposed",
    arm: str = "3dof",
    config_path: str | Path | None = None,
    report_path: str | Path | None = None,
) -> InspectionRunSummary:
    """Run the 6-part YOLO + CrackCNN inspection and sorting cell."""
    resolved_cfg = (
        Path(config_path)
        if config_path is not None
        else (_ROOT_DIR / "config" / ("sorting_6dof.yaml" if arm == "6dof" else "simulation.yaml"))
    )
    runner = ReliableInspectionRunner(config_path=resolved_cfg)

    if headless:
        summary = runner.run_trial(
            trial_name="cli_headless_demo",
            mode=mode,
            object_name=object_name,
            destination_xy=destination_xy,
            randomise=randomise,
            seed=seed,
            viewer=None,
            realtime=False,
        )
    else:
        from manipulation import load_model

        model, data = load_model(runner.sim_cfg.model.path)
        summary = None
        try:
            with mujoco.viewer.launch_passive(model, data) as viewer:
                summary = runner.run_trial(
                    trial_name="cli_viewer_demo",
                    mode=mode,
                    object_name=object_name,
                    destination_xy=destination_xy,
                    randomise=randomise,
                    seed=seed,
                    viewer=viewer,
                    realtime=runner.sim_cfg.simulation.realtime_sync,
                    model=model,
                    data=data,
                )
                while viewer.is_running():
                    mujoco.mj_step(model, data)
                    viewer.sync()
                    if runner.sim_cfg.simulation.realtime_sync:
                        time.sleep(float(model.opt.timestep))
        except KeyboardInterrupt:
            logger.info("Demo interrupted.")
        if summary is None:
            raise RuntimeError("Viewer closed before execution completed")

    log_summary(summary)
    if report_path is not None:
        summary.save_json(report_path)
    return summary


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="YOLO RGB-D vision-guided robotic inspection and sorting"
    )
    parser.add_argument(
        "--object",
        default=None,
        choices=tuple(OBJECT_TO_CLASS.keys()),
    )
    parser.add_argument(
        "--dest",
        nargs=2,
        type=float,
        default=None,
        metavar=("X", "Y"),
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--randomise",
        action="store_true",
        help="Randomise part poses plus defect shapes and locations",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed when --randomise is enabled",
    )
    parser.add_argument(
        "--mode",
        choices=("baseline", "proposed"),
        default="proposed",
        help="Run baseline (unvalidated, no recovery) or proposed (verified + recovery)",
    )
    parser.add_argument(
        "--arm",
        choices=("3dof", "6dof"),
        default="3dof",
        help="Arm platform to run (3dof historical baseline or 6dof shared platform)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional explicit YAML config path overriding --arm",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Optional JSON output path for structured inspection records",
    )

    args = parser.parse_args()
    destination = (args.dest[0], args.dest[1]) if args.dest is not None else None

    summary = run_yolo_vision_guided_pick(
        object_name=args.object,
        destination_xy=destination,
        headless=args.headless,
        randomise=args.randomise,
        seed=args.seed,
        mode=args.mode,
        arm=args.arm,
        config_path=args.config,
        report_path=args.report,
    )
    sys.exit(0 if summary.failed == 0 and summary.total_processed > 0 else 1)


if __name__ == "__main__":
    main()
