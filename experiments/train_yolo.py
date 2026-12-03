
from ultralytics import YOLO

# Load pretrained YOLO11 segmentation model
model = YOLO("yolo11n-seg.pt")

# Fine-tune on our MuJoCo synthetic dataset
results = model.train(
    data="datasets/yolo/inspection_v1/data.yaml",
    epochs=50,
    imgsz=640,
    batch=4,
    device="mps",
    workers=0,
    patience=15,
    project="runs/segment",
    name="inspection_v1",
    seed=42,
    plots=True,
)

print("Training completed.")
print("Best model: runs/segment/inspection_v1/weights/best.pt")
