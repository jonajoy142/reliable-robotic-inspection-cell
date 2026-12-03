
from ultralytics import YOLO

# Load a pretrained YOLO segmentation model
model = YOLO("yolo11n-seg.pt")

# Run inference on our MuJoCo camera image
results = model.predict(
    source="benchmarks/overhead_rgb.png",
    device="mps",
    conf=0.25,
    save=True
)

# Print detections
for result in results:
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            print(
                f"Class: {model.names[class_id]}, "
                f"Confidence: {confidence:.3f}"
            )

    print("Masks available:", result.masks is not None)
