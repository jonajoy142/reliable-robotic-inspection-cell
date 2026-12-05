
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "assets" / "labels"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

labels = {
    "pass": ("PASS", (30, 150, 55)),
    "defect": ("DEFECT", (190, 35, 35)),
    "uncertain": ("UNCERTAIN", (190, 145, 15)),
}

for filename, (text, background) in labels.items():
    image = Image.new("RGB", (512, 192), background)
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf", 76
        )
    except OSError:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), text, font=font)
    x = (512 - (bbox[2] - bbox[0])) // 2
    y = (192 - (bbox[3] - bbox[1])) // 2 - bbox[1]

    draw.text((x, y), text, fill="white", font=font)
    image.save(OUTPUT_DIR / f"{filename}.png")

    print(f"Created: {OUTPUT_DIR / f'{filename}.png'}")
