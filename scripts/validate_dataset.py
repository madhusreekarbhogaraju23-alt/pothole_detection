
from pathlib import Path
from PIL import Image
import hashlib
import math

# Dataset location
DATASET = (
    Path(__file__).resolve().parents[1]
    / "datasets/raw/BharatPotHole/BharatPotHole"
)

SPLITS = ["train", "valid", "test"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}

errors = []
duplicates = []
seen_images = {}

total_images = 0
total_boxes = 0

for split in SPLITS:

    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in EXTENSIONS
    )

    labels = sorted(label_dir.glob("*.txt"))

    print(f"\nChecking {split} dataset...")

    box_count = 0
    negative_images = 0

    image_names = {p.stem for p in images}
    label_names = {p.stem for p in labels}

    # Check for missing images
    for name in label_names - image_names:
        errors.append(f"{split}: Missing image for {name}")

    for image_path in images:

        total_images += 1

        label_path = label_dir / f"{image_path.stem}.txt"

        # Check for corrupted images
        try:
            with Image.open(image_path) as img:
                img.load()
        except Exception:
            errors.append(f"Corrupted image: {image_path}")
            continue

        # Check for duplicate images
        image_hash = hashlib.sha256(
            image_path.read_bytes()
        ).hexdigest()

        if image_hash in seen_images:
            previous_split, previous_path = seen_images[image_hash]

            if previous_split != split:
                duplicates.append(
                    f"{previous_path} <-> {image_path}"
                )
        else:
            seen_images[image_hash] = (split, image_path)

        # Check for missing labels
        if not label_path.exists():
            errors.append(f"Missing label: {image_path}")
            continue

        lines = label_path.read_text().strip().splitlines()

        # Empty labels represent images without potholes
        if not lines:
            negative_images += 1

        # Validate every bounding box
        for line in lines:

            values = line.split()

            if len(values) != 5:
                errors.append(f"Invalid format: {label_path}")
                continue

            try:
                class_id = int(values[0])
                x, y, w, h = map(float, values[1:])
            except ValueError:
                errors.append(f"Invalid values: {label_path}")
                continue

            if class_id != 0:
                errors.append(f"Invalid class ID: {label_path}")
                continue

            if not all(
                math.isfinite(v) and 0 <= v <= 1
                for v in [x, y, w, h]
            ):
                errors.append(f"Invalid coordinates: {label_path}")
                continue

            if w <= 0 or h <= 0:
                errors.append(f"Invalid box size: {label_path}")
                continue

            # Check whether the box exceeds image boundaries
            tolerance = 0.000001

            if (
                x - w / 2 < -tolerance
                or y - h / 2 < -tolerance
                or x + w / 2 > 1 + tolerance
                or y + h / 2 > 1 + tolerance
            ):
                errors.append(f"Box outside image: {label_path}")
                continue

            box_count += 1

    total_boxes += box_count

    print(f"Images: {len(images)}")
    print(f"Labels: {len(labels)}")
    print(f"Valid bounding boxes: {box_count}")
    print(f"Images without potholes: {negative_images}")

print("\n========== VALIDATION REPORT ==========")
print(f"Total images: {total_images}")
print(f"Total valid bounding boxes: {total_boxes}")
print(f"Errors: {len(errors)}")
print(f"Cross-split duplicate matches: {len(duplicates)}")

if errors:
    print("\nDetected errors:")
    for error in errors[:20]:
        print(error)

if duplicates:
    print("\nDuplicate examples:")
    for duplicate in duplicates[:10]:
        print(duplicate)

if not errors and not duplicates:
    print("\nDataset passed these validation checks!")
else:
    print("\nDataset requires further inspection.")
