
from pathlib import Path
from PIL import Image, ImageDraw
import random

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datasets/processed/BharatPotHole_clean"
OUTPUT = ROOT / "outputs/annotation_preview"

SPLITS = ["train", "valid", "test"]

POSITIVE_SAMPLES = 10
NEGATIVE_SAMPLES = 5

random.seed(42)

for split in SPLITS:

    print(f"\nVisualising {split} annotations...")

    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    output_dir = OUTPUT / split
    output_dir.mkdir(parents=True, exist_ok=True)

    positive_images = []
    negative_images = []

    # Separate annotated and unannotated images
    for image_path in sorted(image_dir.iterdir()):

        if image_path.suffix.lower() not in {
            ".jpg", ".jpeg", ".png"
        }:
            continue

        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            raise SystemExit(f"Missing label: {label_path}")

        if label_path.read_text().strip():
            positive_images.append(image_path)
        else:
            negative_images.append(image_path)

    # Randomly select sample images
    samples = random.sample(
        positive_images,
        min(POSITIVE_SAMPLES, len(positive_images))
    )

    samples += random.sample(
        negative_images,
        min(NEGATIVE_SAMPLES, len(negative_images))
    )

    for index, image_path in enumerate(samples, start=1):

        label_path = label_dir / f"{image_path.stem}.txt"

        image = Image.open(image_path).convert("RGB")

        width, height = image.size

        draw = ImageDraw.Draw(image)

        annotations = [
            line
            for line in label_path.read_text().splitlines()
            if line.strip()
        ]

        for line in annotations:

            class_id, x, y, w, h = map(float, line.split())

            # Convert normalised YOLO coordinates
            # into actual pixel coordinates

            x_min = (x - w / 2) * width
            y_min = (y - h / 2) * height

            x_max = (x + w / 2) * width
            y_max = (y + h / 2) * height

            # Draw bounding box
            draw.rectangle(
                [x_min, y_min, x_max, y_max],
                outline="lime",
                width=3
            )

            # Draw class name
            draw.text(
                (x_min, max(0, y_min - 12)),
                "pothole",
                fill="lime"
            )

        category = "positive" if annotations else "negative"

        output_path = (
            output_dir /
            f"{index:02d}_{category}_{image_path.name}"
        )

        image.save(output_path)

        print(
            f"Saved {category} sample {index}: "
            f"{len(annotations)} bounding boxes"
        )

print("\n========== VISUALISATION COMPLETE ==========")
print(f"Output directory: {OUTPUT}")
