
"""YOLO instance segmentation for RGB-D object localisation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from perception.back_projection import backproject_to_world
from perception.camera import RGBDFrame


@dataclass(frozen=True)
class YOLODetection:
    """One YOLO instance-segmentation detection."""

    class_id: int
    class_name: str
    confidence: float
    mask: np.ndarray


@dataclass(frozen=True)
class YOLOLocalisationResult:
    """3D localisation result for one detected object."""

    class_name: str
    confidence: float
    mask: np.ndarray
    pixel_count: int
    valid_depth_count: int
    estimated_surface_world_m: np.ndarray | None
    estimated_center_world_m: np.ndarray | None
    valid: bool
    reason: str


class YOLOSegmenter:
    """Runs a trained YOLO segmentation model on RGB images."""

    def __init__(
        self,
        weights_path: str | Path,
        confidence: float = 0.25,
        device: str = "mps",
    ) -> None:
        weights = Path(weights_path)

        if not weights.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {weights}")

        self.model = YOLO(str(weights))
        self.confidence = confidence
        self.device = device

    def detect(self, rgb: np.ndarray) -> list[YOLODetection]:
        """Return detected objects and binary segmentation masks."""

        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected RGB image with shape (H, W, 3)")

        if rgb.dtype != np.uint8:
            raise ValueError("Expected RGB image with dtype uint8")

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        results = self.model.predict(
            source=bgr,
            conf=self.confidence,
            device=self.device,
            retina_masks=True,
            verbose=False,
        )

        result = results[0]

        if result.masks is None or result.boxes is None:
            return []

        masks = result.masks.data.cpu().numpy()
        detections = []

        for index, mask in enumerate(masks):
            class_id = int(result.boxes.cls[index].item())

            detections.append(
                YOLODetection(
                    class_id=class_id,
                    class_name=self.model.names[class_id],
                    confidence=float(result.boxes.conf[index].item()),
                    mask=mask > 0.5,
                )
            )

        return detections


class YOLOLocaliser:
    """Combines YOLO segmentation with RGB-D for 3D localisation."""

    DEFAULT_HALF_HEIGHTS_M = {
        "block": 0.025,
        "cylinder": 0.030,
        "small_block": 0.018,
    }

    def __init__(
        self,
        weights_path: str | Path,
        table_surface_z_m: float = 0.350,
        confidence: float = 0.25,
        device: str = "mps",
        min_object_pixels: int = 25,
        half_heights_m: dict[str, float] | None = None,
    ) -> None:
        self.segmenter = YOLOSegmenter(
            weights_path=weights_path,
            confidence=confidence,
            device=device,
        )

        self.table_surface_z_m = table_surface_z_m
        self.min_object_pixels = min_object_pixels
        self.half_heights_m = (
            dict(half_heights_m)
            if half_heights_m is not None
            else self.DEFAULT_HALF_HEIGHTS_M.copy()
        )

    def localise(self, frame: RGBDFrame) -> list[YOLOLocalisationResult]:
        """Estimate object surface positions and centres in world coordinates."""

        detections = self.segmenter.detect(frame.rgb)
        results = []

        image_height, image_width = frame.depth_m.shape

        for detection in detections:
            mask = detection.mask

            if mask.shape != (image_height, image_width):
                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (image_width, image_height),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)

            pixel_count = int(np.count_nonzero(mask))
            valid_object_mask = mask & frame.valid_mask
            valid_depth_count = int(np.count_nonzero(valid_object_mask))

            if valid_depth_count < self.min_object_pixels:
                results.append(
                    YOLOLocalisationResult(
                        class_name=detection.class_name,
                        confidence=detection.confidence,
                        mask=mask,
                        pixel_count=pixel_count,
                        valid_depth_count=valid_depth_count,
                        estimated_surface_world_m=None,
                        estimated_center_world_m=None,
                        valid=False,
                        reason="Insufficient valid depth pixels",
                    )
                )
                continue

            vs, us = np.where(valid_object_mask)
            uv = np.column_stack((us, vs))
            depths = frame.depth_m[vs, us]

            points_world, _ = backproject_to_world(
                uv=uv,
                depths_m=depths,
                intrinsics=frame.intrinsics,
                extrinsics=frame.extrinsics,
            )

            if points_world.shape[0] == 0:
                results.append(
                    YOLOLocalisationResult(
                        class_name=detection.class_name,
                        confidence=detection.confidence,
                        mask=mask,
                        pixel_count=pixel_count,
                        valid_depth_count=valid_depth_count,
                        estimated_surface_world_m=None,
                        estimated_center_world_m=None,
                        valid=False,
                        reason="No valid 3D points after back-projection",
                    )
                )
                continue

            # Robust estimate of visible surface position.
            surface_position = np.median(points_world, axis=0)

            half_height = self.half_heights_m.get(detection.class_name)

            if half_height is None:
                results.append(
                    YOLOLocalisationResult(
                        class_name=detection.class_name,
                        confidence=detection.confidence,
                        mask=mask,
                        pixel_count=pixel_count,
                        valid_depth_count=valid_depth_count,
                        estimated_surface_world_m=surface_position,
                        estimated_center_world_m=None,
                        valid=False,
                        reason="Unknown object dimensions for centre estimation",
                    )
                )
                continue

            # Assumes the object rests upright on the known table surface.
            center_position = np.array(
                [
                    surface_position[0],
                    surface_position[1],
                    self.table_surface_z_m + half_height,
                ],
                dtype=float,
            )

            results.append(
                YOLOLocalisationResult(
                    class_name=detection.class_name,
                    confidence=detection.confidence,
                    mask=mask,
                    pixel_count=pixel_count,
                    valid_depth_count=valid_depth_count,
                    estimated_surface_world_m=surface_position,
                    estimated_center_world_m=center_position,
                    valid=True,
                    reason="Localised using YOLO mask, depth and known object geometry",
                )
            )

        return results
