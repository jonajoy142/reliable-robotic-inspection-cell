
"""CNN-based visual crack inspection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = (
    ROOT_DIR / "models" / "crack_classifier" / "best.pt"
)

IMAGE_WIDTH = 224
IMAGE_HEIGHT = 224


def extract_component_crop(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    padding_scale: float = 1.5,
    min_pixels: int = 25,
) -> np.ndarray:
    """Extract a padded square RGB component crop around a boolean segmentation mask."""
    binary_mask = np.asarray(mask) > 0.5
    if binary_mask.shape != image_rgb.shape[:2]:
        binary_mask = cv2.resize(
            binary_mask.astype(np.uint8),
            (image_rgb.shape[1], image_rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

    ys, xs = np.where(binary_mask)
    if len(xs) < min_pixels:
        raise ValueError("YOLO mask is empty or too small")

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    width = x_max - x_min + 1
    height = y_max - y_min + 1
    side = int(max(width, height) * padding_scale)
    center_x = (x_min + x_max) // 2
    center_y = (y_min + y_max) // 2
    half = side // 2

    x1 = max(0, center_x - half)
    y1 = max(0, center_y - half)
    x2 = min(image_rgb.shape[1], center_x + half)
    y2 = min(image_rgb.shape[0], center_y + half)

    crop = image_rgb[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError("Extracted component crop is empty")
    return crop


class CrackCNN(nn.Module):
    """CNN architecture matching the training implementation."""

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


@dataclass
class CrackInspectionResult:
    """Result of a visual crack inspection."""

    decision: str
    crack_probability: float
    normal_probability: float


class CrackInspector:
    """Run CNN-based normal/crack classification."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        device: str | None = None,
        crack_threshold: float = 0.70,
        normal_threshold: float = 0.30,
    ):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Crack classifier not found: {model_path}"
            )

        if device is None:
            device = (
                "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )

        self.device = torch.device(device)

        checkpoint = torch.load(
            model_path,
            map_location=self.device,
            weights_only=True,
        )

        self.model = CrackCNN().to(self.device)
        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )
        self.model.eval()

        self.crack_threshold = crack_threshold
        self.normal_threshold = normal_threshold

    def inspect(
        self,
        image_rgb: np.ndarray,
    ) -> CrackInspectionResult:
        """Classify a cropped RGB component image."""

        if image_rgb is None or image_rgb.size == 0:
            raise ValueError("Inspection image is empty")

        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("Expected an RGB image with 3 channels")

        image = cv2.resize(
            image_rgb,
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )

        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))

        tensor = torch.from_numpy(
            np.ascontiguousarray(image)
        ).float()

        tensor = (tensor - 0.5) / 0.5
        tensor = tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]

        normal_probability = float(probabilities[0].item())
        crack_probability = float(probabilities[1].item())

        if crack_probability >= self.crack_threshold:
            decision = "DEFECT"
        elif normal_probability >= 1.0 - self.normal_threshold:
            decision = "PASS"
        else:
            decision = "UNCERTAIN"

        return CrackInspectionResult(
            decision=decision,
            crack_probability=crack_probability,
            normal_probability=normal_probability,
        )
