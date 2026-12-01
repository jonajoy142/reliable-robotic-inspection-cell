"""3-DOF workspace sampling, CSV export, and optional 3D Matplotlib plot."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from manipulation import (  # noqa: E402
    CollisionChecker,
    ForwardKinematics,
    WorkspaceAnalyzer,
    load_model,
    load_simulation_config,
)


def main() -> None:
    """Sample all 3 joints, classify safety, export CSV, and optionally plot 3D points."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Analyze 3-DOF robot workspace.")
    parser.add_argument(
        "--step-deg",
        type=float,
        default=None,
        help="Sampling step in degrees (defaults to config/simulation.yaml).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional CSV output path (defaults to config/simulation.yaml).",
    )
    parser.add_argument(
        "--save-plot",
        type=Path,
        default=None,
        help="Optional PNG path to save a 3D Matplotlib scatter plot.",
    )
    parser.add_argument(
        "--show-plot",
        action="store_true",
        help="Display an interactive 3D Matplotlib window.",
    )
    args = parser.parse_args()

    cfg = load_simulation_config()
    model, _ = load_model(cfg.model.path)
    fk = ForwardKinematics(
        model,
        site_name=cfg.model.end_effector_site,
        joint_names=cfg.model.joints,
    )
    checker = CollisionChecker.from_config(model, cfg.collision, kinematics=fk)
    analyzer = WorkspaceAnalyzer.from_config(fk, checker, cfg.workspace)

    samples = analyzer.sample_grid(step_deg=args.step_deg)
    summary = analyzer.summarize(samples)
    csv_path = analyzer.export_csv(
        samples, args.output or cfg.workspace.output_csv
    )

    print("3-DOF Discrete Joint-Grid Workspace Analysis")
    print("-" * 96)
    print(f"Total discrete grid samples:           {summary.total_samples}")
    print(f"Samples inside task bounding box:      {summary.in_task_workspace_count}")
    print(f"Collision-free samples (all space):    {summary.collision_free_count}")
    print(f"Valid & collision-free task samples:   {summary.valid_and_collision_free_count}")
    if (
        summary.valid_x_range_m
        and summary.valid_y_range_m
        and summary.valid_z_range_m
    ):
        print(
            f"Sampled valid X: [{summary.valid_x_range_m[0]:.3f}, {summary.valid_x_range_m[1]:.3f}] m | "
            f"Y: [{summary.valid_y_range_m[0]:.3f}, {summary.valid_y_range_m[1]:.3f}] m | "
            f"Z: [{summary.valid_z_range_m[0]:.3f}, {summary.valid_z_range_m[1]:.3f}] m"
        )
    print(
        "Note: Counts reflect the discrete sampled joint grid, not the continuous workspace volume."
    )
    print(f"CSV saved to: {csv_path}")

    if args.save_plot is not None or args.show_plot:
        plotted = analyzer.plot_3d(
            samples,
            output_path=args.save_plot,
            show=args.show_plot,
        )
        if plotted is not None:
            print(f"3D plot saved to: {plotted}")


if __name__ == "__main__":
    main()
