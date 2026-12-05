"""Perception and combined fault-injection scenarios for M11/M12 reliability testing."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import logging

import cv2
import numpy as np

from manipulation.fault_injection import FaultConfig, FaultType
from perception.yolo_localisation import YOLOLocalisationResult

logger = logging.getLogger(__name__)


class PerceptionFaultType(str, Enum):
    """Controlled perception-side faults used to evaluate validation and recovery."""

    NONE = "NONE"
    MISSED_DETECTION = "MISSED_DETECTION"
    LOCALISATION_OFFSET = "LOCALISATION_OFFSET"
    FALSE_POSITIVE_BIN = "FALSE_POSITIVE_BIN"
    UNCERTAIN_CROP_BLUR = "UNCERTAIN_CROP_BLUR"


@dataclass(frozen=True)
class PerceptionFaultConfig:
    """Configuration for a reproducible perception fault."""

    fault_type: PerceptionFaultType = PerceptionFaultType.NONE
    target_index: int = 0
    xy_offset_m: tuple[float, float] = (0.0, -0.07)
    transient: bool = True
    false_positive_xy_m: tuple[float, float] = (0.45, 0.30)


@dataclass(frozen=True)
class CombinedFaultScenario:
    """Combined perception + physical manipulation fault scenario for a trial."""

    name: str
    perception_fault: PerceptionFaultConfig = PerceptionFaultConfig()
    manipulation_fault: FaultConfig = FaultConfig()
    target_part_index: int = 0
    transient_manipulation_fault: bool = True


def apply_perception_fault(
    results: list[YOLOLocalisationResult],
    image_rgb: np.ndarray,
    config: PerceptionFaultConfig,
    observation_attempt: int,
) -> tuple[list[YOLOLocalisationResult], np.ndarray, bool]:
    """Apply a deterministic perception disturbance on an observation pass.

    Returns ``(disturbed_results, disturbed_rgb, applied)``.
    """
    if config.fault_type == PerceptionFaultType.NONE:
        return list(results), image_rgb, False

    if config.transient and observation_attempt > 0:
        return list(results), image_rgb, False

    disturbed = list(results)
    updated_rgb = image_rgb
    applied = False

    if config.fault_type == PerceptionFaultType.MISSED_DETECTION:
        valid_indices = [
            i for i, r in enumerate(disturbed) if r.valid and r.estimated_center_world_m is not None
        ]
        if valid_indices:
            drop_idx = valid_indices[config.target_index % len(valid_indices)]
            logger.warning("Injected MISSED_DETECTION dropping index %d", drop_idx)
            disturbed.pop(drop_idx)
            applied = True

    elif config.fault_type == PerceptionFaultType.LOCALISATION_OFFSET:
        valid_indices = [
            i for i, r in enumerate(disturbed) if r.valid and r.estimated_center_world_m is not None
        ]
        if valid_indices:
            target_indices = (
                valid_indices
                if config.target_index < 0
                else [valid_indices[config.target_index % len(valid_indices)]]
            )
            for idx in target_indices:
                orig = disturbed[idx]
                assert orig.estimated_center_world_m is not None
                shifted = orig.estimated_center_world_m.copy()
                shifted[0] += float(config.xy_offset_m[0])
                shifted[1] += float(config.xy_offset_m[1])
                disturbed[idx] = replace(orig, estimated_center_world_m=shifted)
            logger.warning(
                "Injected LOCALISATION_OFFSET %s on indices %s",
                config.xy_offset_m,
                target_indices,
            )
            applied = True

    elif config.fault_type == PerceptionFaultType.FALSE_POSITIVE_BIN:
        h, w = image_rgb.shape[:2]
        fake_mask = np.zeros((h, w), dtype=bool)
        fake_mask[h // 8 : h // 8 + 40, w // 2 - 20 : w // 2 + 20] = True
        bx, by = config.false_positive_xy_m
        fake_center = np.array([bx, by, 0.375], dtype=float)
        fake_class = (
            disturbed[0].class_name
            if disturbed
            else "block"
        )
        disturbed.insert(
            0,
            YOLOLocalisationResult(
                class_name=fake_class,
                confidence=0.94,
                mask=fake_mask,
                pixel_count=1600,
                valid_depth_count=1600,
                estimated_surface_world_m=fake_center.copy(),
                estimated_center_world_m=fake_center,
                valid=True,
                reason="Injected spurious detection inside bin footprint",
            ),
        )
        logger.warning("Injected FALSE_POSITIVE_BIN (%s) at (%s, %s)", fake_class, bx, by)
        applied = True

    elif config.fault_type == PerceptionFaultType.UNCERTAIN_CROP_BLUR:
        valid_indices = [
            i for i, r in enumerate(disturbed) if r.valid and r.estimated_center_world_m is not None
        ]
        if valid_indices:
            idx = valid_indices[config.target_index % len(valid_indices)]
            # If target_index < 0, blur every valid crop (useful in single-object runs).
            target_indices = valid_indices if config.target_index < 0 else [idx]
            updated_rgb = image_rgb.copy()
            for blur_idx in target_indices:
                mask = disturbed[blur_idx].mask
                if mask.shape != image_rgb.shape[:2]:
                    mask = cv2.resize(
                        mask.astype(np.uint8),
                        (image_rgb.shape[1], image_rgb.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
                ys, xs = np.where(mask)
                if len(xs) > 0:
                    x_min, x_max = int(xs.min()), int(xs.max())
                    y_min, y_max = int(ys.min()), int(ys.max())
                    side = int(max(x_max - x_min + 1, y_max - y_min + 1) * 1.5)
                    cx, cy = (x_min + x_max) // 2, (y_min + y_max) // 2
                    half = side // 2
                    x1 = max(0, cx - half)
                    y1 = max(0, cy - half)
                    x2 = min(image_rgb.shape[1], cx + half)
                    y2 = min(image_rgb.shape[0], cy + half)
                    patch = updated_rgb[y1:y2, x1:x2]
                    mean_colour = np.mean(patch, axis=(0, 1), keepdims=True)
                    updated_rgb[y1:y2, x1:x2] = np.clip(
                        0.24 * patch + 0.76 * mean_colour, 0, 255
                    ).astype(np.uint8)
                    applied = True
            logger.warning("Injected UNCERTAIN_CROP_BLUR on indices %s", target_indices)

    return disturbed, updated_rgb, applied


__all__ = [
    "CombinedFaultScenario",
    "FaultConfig",
    "FaultType",
    "PerceptionFaultConfig",
    "PerceptionFaultType",
    "apply_perception_fault",
]
