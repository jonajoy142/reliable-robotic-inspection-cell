"""Workspace sampling, collision-aware classification, CSV export, and 3D plotting."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import itertools
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from manipulation.collision_checker import CollisionChecker
from manipulation.config import WorkspaceBounds, WorkspaceConfig
from manipulation.kinematics import ForwardKinematics


@dataclass(frozen=True)
class WorkspaceSample:
    """Single sampled joint configuration with FK position and safety flags."""

    joint_names: tuple[str, ...]
    angles_deg: tuple[float, ...]
    angles_rad: tuple[float, ...]
    x_m: float
    y_m: float
    z_m: float
    in_task_workspace: bool
    collision_free: bool
    collision_details: str

    @property
    def is_valid(self) -> bool:
        """Return True only when inside task bounds AND collision-free."""
        return self.in_task_workspace and self.collision_free


@dataclass(frozen=True)
class WorkspaceSummary:
    """Aggregate counts and coordinate ranges across sampled configurations."""

    total_samples: int
    in_task_workspace_count: int
    collision_free_count: int
    valid_and_collision_free_count: int
    valid_x_range_m: tuple[float, float] | None
    valid_y_range_m: tuple[float, float] | None
    valid_z_range_m: tuple[float, float] | None


class WorkspaceAnalyzer:
    """Samples joint space within model limits and evaluates task reachability."""

    def __init__(
        self,
        kinematics: ForwardKinematics,
        collision_checker: CollisionChecker,
        bounds: WorkspaceBounds,
        default_step_deg: float = 30.0,
    ) -> None:
        if default_step_deg <= 0.0:
            raise ValueError("default_step_deg must be positive")
        self.kinematics = kinematics
        self.collision_checker = collision_checker
        self.bounds = bounds
        self.default_step_deg = float(default_step_deg)

    @classmethod
    def from_config(
        cls,
        kinematics: ForwardKinematics,
        collision_checker: CollisionChecker,
        config: WorkspaceConfig,
    ) -> WorkspaceAnalyzer:
        """Construct ``WorkspaceAnalyzer`` from ``WorkspaceConfig``."""
        return cls(
            kinematics=kinematics,
            collision_checker=collision_checker,
            bounds=config.task_bounds,
            default_step_deg=config.sample_step_deg,
        )

    @staticmethod
    def _joint_grid_deg(lower_rad: float, upper_rad: float, step_deg: float) -> np.ndarray:
        """Generate deterministic degree samples inside ``[lower_rad, upper_rad]``."""
        lo_deg = math.ceil(math.degrees(lower_rad) / step_deg) * step_deg
        hi_deg = math.floor(math.degrees(upper_rad) / step_deg) * step_deg
        if lo_deg > hi_deg:
            return np.asarray([math.degrees(0.5 * (lower_rad + upper_rad))], dtype=float)
        count = int(round((hi_deg - lo_deg) / step_deg)) + 1
        return np.linspace(lo_deg, hi_deg, count, dtype=float)

    def sample_grid(self, step_deg: float | None = None) -> list[WorkspaceSample]:
        """Sample discrete configurations across all model joint limits."""
        step = self.default_step_deg if step_deg is None else float(step_deg)
        if step <= 0.0:
            raise ValueError("step_deg must be positive")

        limits = self.kinematics.joint_limits
        grids = [
            self._joint_grid_deg(lo, hi, step)
            for lo, hi in zip(limits.lower_rad, limits.upper_rad)
        ]

        samples: list[WorkspaceSample] = []
        for combo_deg in itertools.product(*grids):
            angles_deg = tuple(float(a) for a in combo_deg)
            q_rad = np.radians(angles_deg)
            pos = self.kinematics.evaluate(q_rad)
            report = self.collision_checker.check_configuration(q_rad)
            in_bounds = self.bounds.contains(pos)
            details = (
                ""
                if report.is_collision_free
                else "; ".join(
                    f"{p.geom1}<->{p.geom2}"
                    for p in (*report.robot_table_collisions, *report.self_collisions)
                )
            )
            samples.append(
                WorkspaceSample(
                    joint_names=limits.names,
                    angles_deg=angles_deg,
                    angles_rad=tuple(float(r) for r in q_rad),
                    x_m=float(pos[0]),
                    y_m=float(pos[1]),
                    z_m=float(pos[2]),
                    in_task_workspace=in_bounds,
                    collision_free=report.is_collision_free,
                    collision_details=details,
                )
            )
        return samples

    @staticmethod
    def summarize(samples: Sequence[WorkspaceSample]) -> WorkspaceSummary:
        """Compute summary statistics distinguishing geometric vs collision-free samples."""
        in_task = [s for s in samples if s.in_task_workspace]
        col_free = [s for s in samples if s.collision_free]
        valid = [s for s in samples if s.is_valid]

        x_range = (min(s.x_m for s in valid), max(s.x_m for s in valid)) if valid else None
        y_range = (min(s.y_m for s in valid), max(s.y_m for s in valid)) if valid else None
        z_range = (min(s.z_m for s in valid), max(s.z_m for s in valid)) if valid else None

        return WorkspaceSummary(
            total_samples=len(samples),
            in_task_workspace_count=len(in_task),
            collision_free_count=len(col_free),
            valid_and_collision_free_count=len(valid),
            valid_x_range_m=x_range,
            valid_y_range_m=y_range,
            valid_z_range_m=z_range,
        )

    @staticmethod
    def export_csv(
        samples: Sequence[WorkspaceSample], output_path: Path | str
    ) -> Path:
        """Write sampled workspace rows to CSV and return the resolved path."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joint_names = (
            samples[0].joint_names
            if samples
            else ("base_yaw_joint", "shoulder_joint", "elbow_joint")
        )
        deg_headers = [f"{name.removesuffix('_joint')}_deg" for name in joint_names]
        rad_headers = [f"{name.removesuffix('_joint')}_rad" for name in joint_names]

        with target.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    *deg_headers,
                    *rad_headers,
                    "x_m",
                    "y_m",
                    "z_m",
                    "in_task_workspace",
                    "collision_free",
                    "valid_safe_workspace",
                    "collision_details",
                ]
            )
            for s in samples:
                writer.writerow(
                    [
                        *(f"{a:.2f}" for a in s.angles_deg),
                        *(f"{r:.6f}" for r in s.angles_rad),
                        f"{s.x_m:.6f}",
                        f"{s.y_m:.6f}",
                        f"{s.z_m:.6f}",
                        s.in_task_workspace,
                        s.collision_free,
                        s.is_valid,
                        s.collision_details,
                    ]
                )
        return target

    @staticmethod
    def plot_3d(
        samples: Sequence[WorkspaceSample],
        output_path: Path | str | None = None,
        show: bool = False,
    ) -> Path | None:
        """Render a 3D scatter plot of safe vs colliding task-space samples."""
        import matplotlib

        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        safe = [s for s in samples if s.is_valid]
        unsafe_in_box = [s for s in samples if s.in_task_workspace and not s.collision_free]

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        if safe:
            ax.scatter(
                [s.x_m for s in safe],
                [s.y_m for s in safe],
                [s.z_m for s in safe],
                c="tab:green",
                s=12,
                alpha=0.65,
                label=f"Safe task samples ({len(safe)})",
            )
        if unsafe_in_box:
            ax.scatter(
                [s.x_m for s in unsafe_in_box],
                [s.y_m for s in unsafe_in_box],
                [s.z_m for s in unsafe_in_box],
                c="tab:red",
                marker="x",
                s=18,
                alpha=0.8,
                label=f"Colliding in task box ({len(unsafe_in_box)})",
            )

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.set_title("3-DOF Sampled Workspace (Discrete Joint Grid)")
        ax.legend(loc="upper right")

        saved_path: Path | None = None
        if output_path is not None:
            saved_path = Path(output_path)
            saved_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(saved_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
        return saved_path
