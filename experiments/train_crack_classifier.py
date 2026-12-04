
"""Train a lightweight CNN for simulated crack classification."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT_DIR / "datasets" / "inspection" / "crack_v1"
MODEL_DIR = ROOT_DIR / "models" / "crack_classifier"

IMAGE_WIDTH = 224
IMAGE_HEIGHT = 224
BATCH_SIZE = 16
EPOCHS = 35
LEARNING_RATE = 0.001

CLASS_TO_ID = {"normal": 0, "crack": 1}


class CrackDataset(Dataset):
    """Load labelled images and apply light training augmentation."""

    def __init__(self, split: str, augment: bool = False):
        self.augment = augment
        self.samples = []

        for class_name, label in CLASS_TO_ID.items():
            folder = DATASET_DIR / split / class_name

            if not folder.exists():
                raise FileNotFoundError(folder)

            for path in sorted(folder.glob("*.png")):
                self.samples.append((path, label))

        if not self.samples:
            raise RuntimeError(f"No images found for split: {split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]

        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(f"Could not read image: {path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.augment:
            if random.random() < 0.5:
                image = cv2.flip(image, 1)

            if random.random() < 0.5:
                image = cv2.flip(image, 0)

            angle = random.uniform(-25.0, 25.0)
            scale = random.uniform(0.72, 1.12)
            height, width = image.shape[:2]

            matrix = cv2.getRotationMatrix2D(
                (width / 2, height / 2),
                angle,
                scale,
            )
            matrix[0, 2] += random.uniform(-0.06, 0.06) * width
            matrix[1, 2] += random.uniform(-0.06, 0.06) * height

            image = cv2.warpAffine(
                image,
                matrix,
                (width, height),
                borderMode=cv2.BORDER_REPLICATE,
            )

        image = cv2.resize(
            image,
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )

        image = image.astype(np.float32) / 255.0

        # Convert HWC to CHW.
        image = np.transpose(image, (2, 0, 1))

        tensor = torch.from_numpy(
            np.ascontiguousarray(image)
        )

        # Normalise to approximately [-1, 1].
        tensor = (tensor - 0.5) / 0.5

        return tensor, torch.tensor(label, dtype=torch.long)


class CrackCNN(nn.Module):
    """Small CNN for normal-versus-crack classification."""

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
        x = self.features(x)
        return self.classifier(x)


def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            total_correct += (predictions == labels).sum().item()
            total += labels.size(0)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    return (
        total_loss / total,
        total_correct / total,
        all_predictions,
        all_labels,
    )


def print_metrics(predictions, labels):
    # Class 1 is the positive class: crack.
    tp = sum(p == 1 and y == 1 for p, y in zip(predictions, labels))
    tn = sum(p == 0 and y == 0 for p, y in zip(predictions, labels))
    fp = sum(p == 1 and y == 0 for p, y in zip(predictions, labels))
    fn = sum(p == 0 and y == 1 for p, y in zip(predictions, labels))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    print("\nTest results")
    print("-" * 35)
    print(f"True normal:    {tn}")
    print(f"False crack:    {fp}")
    print(f"Missed cracks:  {fn}")
    print(f"Detected crack: {tp}")
    print(f"Crack precision: {precision:.4f}")
    print(f"Crack recall:    {recall:.4f}")
    print(f"Crack F1-score:  {f1:.4f}")


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Training device: {device}")

    train_dataset = CrackDataset("train", augment=True)
    val_dataset = CrackDataset("val")
    test_dataset = CrackDataset("test")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    print(f"Training images:   {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")
    print(f"Test images:       {len(test_dataset)}")

    model = CrackCNN().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = MODEL_DIR / "best.pt"

    best_val_accuracy = 0.0
    best_val_loss = float("inf")
    patience = 8
    epochs_without_improvement = 0

    for epoch in range(EPOCHS):
        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_accuracy = correct / total

        val_loss, val_accuracy, _, _ = evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Train acc: {train_accuracy:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val acc: {val_accuracy:.4f}"
        )

        improved = (val_accuracy > best_val_accuracy) or (
            val_accuracy == best_val_accuracy
            and val_loss < best_val_loss - 1e-4
        )
        if improved:
            best_val_accuracy = val_accuracy
            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": CLASS_TO_ID,
                    "image_width": IMAGE_WIDTH,
                    "image_height": IMAGE_HEIGHT,
                },
                best_model_path,
            )

            print("  Saved new best model.")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("Early stopping.")
            break

    # Evaluate the best checkpoint on the untouched test set.
    checkpoint = torch.load(
        best_model_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_accuracy, predictions, labels = evaluate(
        model,
        test_loader,
        criterion,
        device,
    )

    print(f"\nBest validation accuracy: {best_val_accuracy:.4f}")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")

    print_metrics(predictions, labels)

    print(f"\nModel saved to: {best_model_path}")


if __name__ == "__main__":
    main()
