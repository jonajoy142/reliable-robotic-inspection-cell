from pathlib import Path
import cv2

root = Path("datasets/yolo/inspection_v1/debug")

image = cv2.imread(str(root / "sample_rgb.png"))
label_file = root / "sample_rgb.txt"

height, width = image.shape[:2]

names = {
    0: "block",
    1: "cylinder",
    2: "small_block",
}

for line in label_file.read_text().splitlines():
    values = line.split()
    class_id = int(values[0])

    points = [
        (int(float(values[i]) * width),
         int(float(values[i + 1]) * height))
        for i in range(1, len(values), 2)
    ]

    polygon = __import__("numpy").array(points, dtype="int32")

    cv2.polylines(image, [polygon], True, (0, 255, 0), 2)

    x, y = points[0]
    cv2.putText(
        image,
        names[class_id],
        (x, y - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        1,
    )

cv2.imwrite(str(root / "verified_labels.png"), image)
print("Saved:", root / "verified_labels.png")