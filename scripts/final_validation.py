
from pathlib import Path
from collections import defaultdict
from PIL import Image
import hashlib
import math
import csv
import re
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets/processed/BharatPotHole_clean"

SPLITS = ["train", "valid", "test"]

errors = []
seen_hashes = {}
recording_splits = defaultdict(set)
manifest_groups = defaultdict(set)

total_images = 0
total_boxes = 0
total_positive = 0
total_negative = 0

# ==========================================
# 1. VALIDATE DATA.YAML
# ==========================================

print("Checking data.yaml...")

with open(DATASET / "data.yaml") as file:
    config = yaml.safe_load(file)

expected_config = {
    "path": str(DATASET),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": 1,
    "names": ["pothole"]
}

for key, expected in expected_config.items():
    if config.get(key) != expected:
        errors.append(f"Incorrect YAML field: {key}")

# ==========================================
# 2. VALIDATE IMAGES AND ANNOTATIONS
# ==========================================

for split in SPLITS:

    print(f"\nValidating {split} dataset...")

    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    labels = list(label_dir.glob("*.txt"))

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    for stem in image_stems - label_stems:
        errors.append(f"Missing label: {split}/{stem}")

    for stem in label_stems - image_stems:
        errors.append(f"Orphan label: {split}/{stem}")

    if len(image_stems) != len(images):
        errors.append(f"Duplicate image stems: {split}")

    if not images:
        errors.append(f"Empty split: {split}")

    boxes = 0
    positive = 0
    negative = 0

    for image_path in images:

        total_images += 1

        # Verify image readability
        try:
            with Image.open(image_path) as image:
                image.load()
        except Exception as e:
            errors.append(f"Corrupted image: {image_path}: {e}")

        # Check exact duplicate images
        image_hash = hashlib.sha256(
            image_path.read_bytes()
        ).hexdigest()

        if image_hash in seen_hashes:
            errors.append(
                f"Duplicate image: {image_path} "
                f"and {seen_hashes[image_hash]}"
            )
        else:
            seen_hashes[image_hash] = image_path

        # Check recording groups
        match = re.match(
            r"^(.+?)_frame_\d+",
            image_path.stem
        )

        if match:
            recording = match.group(1)

            if recording.startswith("signal-"):
                recording = re.sub(r"_\d+$", "", recording)

            recording_splits[recording].add(split)
        else:
            errors.append(f"Unknown recording: {image_path}")

        # Check corresponding label
        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        annotations = [
            line for line in label_path.read_text().splitlines()
            if line.strip()
        ]

        if annotations:
            positive += 1
        else:
            negative += 1

        for line in annotations:

            try:
                values = list(map(float, line.split()))

                if len(values) != 5:
                    raise ValueError("Expected five values")

                if not all(math.isfinite(v) for v in values):
                    raise ValueError("Non-finite coordinates")

                class_id, x, y, w, h = values

                if class_id != 0:
                    raise ValueError("Invalid class ID")

                if not all(0 <= v <= 1 for v in [x, y, w, h]):
                    raise ValueError("Coordinates outside range")

                if w <= 0 or h <= 0:
                    raise ValueError("Invalid box dimensions")

                tolerance = 1e-6

                if (
                    x - w / 2 < -tolerance
                    or y - h / 2 < -tolerance
                    or x + w / 2 > 1 + tolerance
                    or y + h / 2 > 1 + tolerance
                ):
                    raise ValueError("Bounding box outside image")

                boxes += 1

            except ValueError as e:
                errors.append(f"{label_path}: {e}")

    total_boxes += boxes
    total_positive += positive
    total_negative += negative

    print(f"Images: {len(images)}")
    print(f"Labels: {len(labels)}")
    print(f"Annotated images: {positive}")
    print(f"Unannotated images: {negative}")
    print(f"Valid bounding boxes: {boxes}")

# ==========================================
# 3. CHECK RECORDING LEAKAGE
# ==========================================

print("\nChecking recording leakage...")

overlapping_groups = {
    group: splits
    for group, splits in recording_splits.items()
    if len(splits) > 1
}

for group, splits in overlapping_groups.items():
    errors.append(f"Recording leakage: {group}: {splits}")

# Check merged recording groups from manifest
with open(DATASET / "split_manifest.csv") as file:
    reader = csv.DictReader(file)

    for row in reader:
        manifest_groups[row["recording_group"]].add(
            row["new_split"]
        )

for group, splits in manifest_groups.items():
    if len(splits) > 1:
        errors.append(f"Merged group leakage: {group}")

# ==========================================
# 4. FINAL REPORT
# ==========================================

print("\n========== FINAL VALIDATION REPORT ==========")

print(f"Total images: {total_images}")
print(f"Total annotated images: {total_positive}")
print(f"Total unannotated images: {total_negative}")
print(f"Total valid bounding boxes: {total_boxes}")
print(f"Unique image hashes: {len(seen_hashes)}")
print(f"Overlapping recording groups: {len(overlapping_groups)}")
print(f"Total errors: {len(errors)}")

if errors:

    print("\nVALIDATION FAILED")

    for error in errors[:30]:
        print(error)

    raise SystemExit(1)

else:

    print("\nVALIDATION PASSED")
    print("Dataset passed automated structural checks.")
