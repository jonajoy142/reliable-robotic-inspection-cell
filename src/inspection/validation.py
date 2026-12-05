"""Camera-only detection validation and vision-based part identity assignment."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from manipulation.config import WorkspaceBounds
from perception.yolo_localisation import YOLOLocalisationResult


@dataclass(frozen=True)
class BinExclusionZone:
    """Axis-aligned XY footprint where sorting bins reside (excluded from pick targets)."""

    name: str
    center_x_m: float
    center_y_m: float
    half_width_x_m: float = 0.095
    half_length_y_m: float = 0.160

    def contains_xy(self, x_m: float, y_m: float) -> bool:
        return (
            abs(x_m - self.center_x_m) <= self.half_width_x_m
            and abs(y_m - self.center_y_m) <= self.half_length_y_m
        )


DEFAULT_BIN_ZONES: tuple[BinExclusionZone, ...] = (
    BinExclusionZone(name="pass_bin", center_x_m=0.27, center_y_m=0.305),
    BinExclusionZone(name="defect_bin", center_x_m=0.45, center_y_m=0.305),
    BinExclusionZone(name="uncertain_bin", center_x_m=0.63, center_y_m=0.305),
)

DEFAULT_GRASP_Z_OFFSETS_M: dict[str, float] = {
    "block": 0.012,
    "cylinder": 0.008,
    "small_block": 0.010,
}

DEFAULT_HALF_HEIGHTS_M: dict[str, float] = {
    "block": 0.025,
    "cylinder": 0.030,
    "small_block": 0.018,
}


@dataclass(frozen=True)
class ValidatedDetection:
    """Accepted YOLO detection with an independent camera-assigned part identifier."""

    vision_id: str
    class_name: str
    confidence: float
    mask: np.ndarray
    estimated_surface_world_m: np.ndarray
    estimated_center_world_m: np.ndarray
    pixel_count: int
    valid_depth_count: int


@dataclass(frozen=True)
class RejectedDetection:
    """Detection rejected during validation with an explicit audit reason."""

    class_name: str
    confidence: float
    estimated_center_world_m: tuple[float, float, float] | None
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "estimated_center_world_m": (
                [round(float(v), 4) for v in self.estimated_center_world_m]
                if self.estimated_center_world_m is not None
                else None
            ),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class DetectionValidationReport:
    """Summary of accepted and rejected detections from one camera observation."""

    accepted: tuple[ValidatedDetection, ...]
    rejected: tuple[RejectedDetection, ...]


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    if a.shape != b.shape:
        return 0.0
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 0.0
    return float(np.count_nonzero(a & b)) / float(union)


class DetectionValidator:
    """Validate YOLO RGB-D detections strictly from vision measurements and workspace geometry."""

    def __init__(
        self,
        workspace_bounds: WorkspaceBounds,
        min_confidence: float = 0.25,
        max_mask_iou: float = 0.45,
        min_center_separation_m: float = 0.055,
        table_surface_z_m: float = 0.350,
        max_z_deviation_m: float = 0.045,
        bin_zones: Sequence[BinExclusionZone] = DEFAULT_BIN_ZONES,
        grasp_z_offsets_m: Mapping[str, float] | None = None,
        half_heights_m: Mapping[str, float] | None = None,
    ) -> None:
        self.workspace_bounds = workspace_bounds
        self.min_confidence = float(min_confidence)
        self.max_mask_iou = float(max_mask_iou)
        self.min_center_separation_m = float(min_center_separation_m)
        self.table_surface_z_m = float(table_surface_z_m)
        self.max_z_deviation_m = float(max_z_deviation_m)
        self.bin_zones = tuple(bin_zones)
        self.grasp_z_offsets_m = dict(grasp_z_offsets_m or DEFAULT_GRASP_Z_OFFSETS_M)
        self.half_heights_m = dict(half_heights_m or DEFAULT_HALF_HEIGHTS_M)

    def _reject(
        self,
        result: YOLOLocalisationResult,
        reason: str,
    ) -> RejectedDetection:
        coords = (
            tuple(float(v) for v in result.estimated_center_world_m)
            if result.estimated_center_world_m is not None
            else None
        )
        return RejectedDetection(
            class_name=result.class_name,
            confidence=float(result.confidence),
            estimated_center_world_m=coords,
            reason=reason,
        )

    def validate(
        self,
        results: Sequence[YOLOLocalisationResult],
        allowed_classes: set[str] | None = None,
    ) -> DetectionValidationReport:
        """Filter invalid, bin-located, out-of-bounds, and duplicate detections."""
        ordered = sorted(
            results,
            key=lambda r: (
                -float(r.confidence),
                float(r.estimated_center_world_m[0]) if r.estimated_center_world_m is not None else 0.0,
                float(r.estimated_center_world_m[1]) if r.estimated_center_world_m is not None else 0.0,
            ),
        )

        accepted_raw: list[YOLOLocalisationResult] = []
        rejected: list[RejectedDetection] = []

        for result in ordered:
            if not result.valid or result.estimated_center_world_m is None:
                rejected.append(self._reject(result, f"Invalid localisation: {result.reason}"))
                continue

            if allowed_classes is not None and result.class_name not in allowed_classes:
                rejected.append(self._reject(result, f"Class '{result.class_name}' filtered out"))
                continue

            if float(result.confidence) < self.min_confidence:
                rejected.append(
                    self._reject(
                        result,
                        f"Confidence {result.confidence:.3f} below threshold {self.min_confidence:.3f}",
                    )
                )
                continue

            center = np.asarray(result.estimated_center_world_m, dtype=float)
            x_m, y_m, z_m = float(center[0]), float(center[1]), float(center[2])

            if any(zone.contains_xy(x_m, y_m) for zone in self.bin_zones):
                rejected.append(self._reject(result, "Detection lies inside sorting bin exclusion zone"))
                continue

            grasp_z = z_m + self.grasp_z_offsets_m.get(result.class_name, 0.010)
            grasp_xyz = np.array([x_m, y_m, grasp_z], dtype=float)
            if not self.workspace_bounds.contains(grasp_xyz):
                rejected.append(self._reject(result, "Estimated grasp point outside task workspace"))
                continue

            expected_z = self.table_surface_z_m + self.half_heights_m.get(result.class_name, 0.025)
            if abs(z_m - expected_z) > self.max_z_deviation_m:
                rejected.append(
                    self._reject(
                        result,
                        f"Estimated Z={z_m:.4f}m inconsistent with table height {expected_z:.4f}m",
                    )
                )
                continue

            is_duplicate = False
            for existing in accepted_raw:
                assert existing.estimated_center_world_m is not None
                xy_dist = math.hypot(
                    x_m - float(existing.estimated_center_world_m[0]),
                    y_m - float(existing.estimated_center_world_m[1]),
                )
                iou = _mask_iou(result.mask, existing.mask)
                if iou >= self.max_mask_iou or xy_dist < self.min_center_separation_m:
                    rejected.append(
                        self._reject(
                            result,
                            f"Duplicate detection (iou={iou:.2f}, xy_dist={xy_dist:.3f}m)",
                        )
                    )
                    is_duplicate = True
                    break

            if not is_duplicate:
                accepted_raw.append(result)

        # Sort spatially for deterministic left-to-right / front-to-back ID assignment.
        accepted_raw.sort(
            key=lambda r: (
                float(r.estimated_center_world_m[0]),  # type: ignore[index]
                float(r.estimated_center_world_m[1]),  # type: ignore[index]
            )
        )

        validated = tuple(
            ValidatedDetection(
                vision_id=f"det_{idx:02d}_{res.class_name}",
                class_name=res.class_name,
                confidence=float(res.confidence),
                mask=res.mask,
                estimated_surface_world_m=np.asarray(res.estimated_surface_world_m, dtype=float),
                estimated_center_world_m=np.asarray(res.estimated_center_world_m, dtype=float),
                pixel_count=res.pixel_count,
                valid_depth_count=res.valid_depth_count,
            )
            for idx, res in enumerate(accepted_raw, start=1)
        )
        return DetectionValidationReport(accepted=validated, rejected=tuple(rejected))
