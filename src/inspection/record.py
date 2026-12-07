"""Structured inspection records and run summaries for M10/M11/M12."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RecoveryAttempt:
    """Single bounded recovery action recorded when an anomaly occurs."""

    attempt_number: int
    trigger_stage: str
    trigger_reason: str
    action_taken: str
    recovered: bool
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_number": self.attempt_number,
            "trigger_stage": self.trigger_stage,
            "trigger_reason": self.trigger_reason,
            "action_taken": self.action_taken,
            "recovered": self.recovered,
            "duration_s": round(float(self.duration_s), 4),
        }


@dataclass(frozen=True)
class InspectionRecord:
    """Complete per-part audit record linking perception, inspection, verification, and recovery."""

    part_id: str
    yolo_class: str
    yolo_confidence: float
    detected_xyz_m: tuple[float, float, float]
    sim_body_name: str | None = None
    localisation_error_m: float | None = None
    normal_probability: float | None = None
    crack_probability: float | None = None
    inspection_decision: str = "NOT_INSPECTED"
    destination_label: str | None = None
    destination_xy: tuple[float, float] | None = None
    grasp_verified: bool = False
    grasp_state: str | None = None
    grasp_evidence: str | None = None
    placement_verified: bool = False
    placement_outcome: str | None = None
    placement_evidence: str | None = None
    recovery_history: tuple[RecoveryAttempt, ...] = field(default_factory=tuple)
    final_status: str = "PENDING"
    failure_reason: str | None = None
    execution_time_s: float = 0.0
    pose_relaxation_used: bool = False
    max_tilt_deg: float = 0.0
    pose_relaxation_events: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "part_id": self.part_id,
            "sim_body_name": self.sim_body_name,
            "yolo_class": self.yolo_class,
            "yolo_confidence": round(float(self.yolo_confidence), 4),
            "detected_xyz_m": [round(float(v), 4) for v in self.detected_xyz_m],
            "localisation_error_m": (
                round(float(self.localisation_error_m), 4)
                if self.localisation_error_m is not None
                else None
            ),
            "normal_probability": (
                round(float(self.normal_probability), 4)
                if self.normal_probability is not None
                else None
            ),
            "crack_probability": (
                round(float(self.crack_probability), 4)
                if self.crack_probability is not None
                else None
            ),
            "inspection_decision": self.inspection_decision,
            "destination_label": self.destination_label,
            "destination_xy": (
                [round(float(v), 4) for v in self.destination_xy]
                if self.destination_xy is not None
                else None
            ),
            "grasp_verified": self.grasp_verified,
            "grasp_state": self.grasp_state,
            "grasp_evidence": self.grasp_evidence,
            "placement_verified": self.placement_verified,
            "placement_outcome": self.placement_outcome,
            "placement_evidence": self.placement_evidence,
            "recovery_history": [attempt.to_dict() for attempt in self.recovery_history],
            "recovery_attempts": len(self.recovery_history),
            "final_status": self.final_status,
            "failure_reason": self.failure_reason,
            "execution_time_s": round(float(self.execution_time_s), 4),
            "pose_relaxation_used": self.pose_relaxation_used,
            "max_tilt_deg": round(float(self.max_tilt_deg), 2),
            "pose_relaxation_events": list(self.pose_relaxation_events),
        }


@dataclass(frozen=True)
class InspectionRunSummary:
    """Aggregated telemetry and records for one multi-part inspection cell run."""

    trial_name: str
    mode: str
    seed: int | None
    total_detected: int
    rejected_detections: int
    total_processed: int
    succeeded: int
    recovered: int
    failed: int
    uncertain_routed: int
    total_time_s: float
    records: tuple[InspectionRecord, ...]
    rejected_details: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    perception_faults_injected: int = 0
    manipulation_faults_injected: int = 0
    recovery_attempted_events: int = 0
    recovery_succeeded_events: int = 0
    arm_type: str = "3dof"

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_name": self.trial_name,
            "arm_type": self.arm_type,
            "mode": self.mode,
            "seed": self.seed,
            "total_detected": self.total_detected,
            "rejected_detections": self.rejected_detections,
            "total_processed": self.total_processed,
            "succeeded": self.succeeded,
            "recovered": self.recovered,
            "failed": self.failed,
            "uncertain_routed": self.uncertain_routed,
            "perception_faults_injected": self.perception_faults_injected,
            "manipulation_faults_injected": self.manipulation_faults_injected,
            "recovery_attempted_events": self.recovery_attempted_events,
            "recovery_succeeded_events": self.recovery_succeeded_events,
            "total_time_s": round(float(self.total_time_s), 4),
            "records": [record.to_dict() for record in self.records],
            "rejected_details": list(self.rejected_details),
        }

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    def save_records_csv(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "part_id",
            "sim_body_name",
            "yolo_class",
            "yolo_confidence",
            "detected_x_m",
            "detected_y_m",
            "detected_z_m",
            "localisation_error_m",
            "normal_probability",
            "crack_probability",
            "inspection_decision",
            "destination_label",
            "destination_x_m",
            "destination_y_m",
            "grasp_verified",
            "grasp_state",
            "placement_verified",
            "placement_outcome",
            "recovery_attempts",
            "final_status",
            "failure_reason",
            "execution_time_s",
        ]
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for rec in self.records:
                writer.writerow(
                    {
                        "part_id": rec.part_id,
                        "sim_body_name": rec.sim_body_name or "",
                        "yolo_class": rec.yolo_class,
                        "yolo_confidence": f"{rec.yolo_confidence:.4f}",
                        "detected_x_m": f"{rec.detected_xyz_m[0]:.4f}",
                        "detected_y_m": f"{rec.detected_xyz_m[1]:.4f}",
                        "detected_z_m": f"{rec.detected_xyz_m[2]:.4f}",
                        "localisation_error_m": (
                            f"{rec.localisation_error_m:.4f}"
                            if rec.localisation_error_m is not None
                            else ""
                        ),
                        "normal_probability": (
                            f"{rec.normal_probability:.4f}"
                            if rec.normal_probability is not None
                            else ""
                        ),
                        "crack_probability": (
                            f"{rec.crack_probability:.4f}"
                            if rec.crack_probability is not None
                            else ""
                        ),
                        "inspection_decision": rec.inspection_decision,
                        "destination_label": rec.destination_label or "",
                        "destination_x_m": (
                            f"{rec.destination_xy[0]:.4f}" if rec.destination_xy else ""
                        ),
                        "destination_y_m": (
                            f"{rec.destination_xy[1]:.4f}" if rec.destination_xy else ""
                        ),
                        "grasp_verified": rec.grasp_verified,
                        "grasp_state": rec.grasp_state or "",
                        "placement_verified": rec.placement_verified,
                        "placement_outcome": rec.placement_outcome or "",
                        "recovery_attempts": len(rec.recovery_history),
                        "final_status": rec.final_status,
                        "failure_reason": rec.failure_reason or "",
                        "execution_time_s": f"{rec.execution_time_s:.4f}",
                    }
                )
        return out
