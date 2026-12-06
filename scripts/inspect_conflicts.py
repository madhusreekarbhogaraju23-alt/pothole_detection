from pathlib import Path
from collections import defaultdict
import hashlib

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets/processed/BharatPotHole"

SPLITS = ["train", "valid", "test"]

hash_groups = defaultdict(list)

for split in SPLITS:

    for image in sorted((DATASET / split / "images").iterdir()):

        if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        label = DATASET / split / "labels" / f"{image.stem}.txt"

        image_hash = hashlib.sha256(image.read_bytes()).hexdigest()

        annotations = tuple(sorted(
            tuple(map(float, line.split()))
            for line in label.read_text().splitlines()
            if line.strip()
        ))

        hash_groups[image_hash].append(
            (split, image, annotations)
        )

duplicate_groups = 0
conflicting_groups = 0

for image_hash, records in hash_groups.items():

    if len(records) < 2:
        continue

    duplicate_groups += 1

    unique_annotations = {
        record[2] for record in records
    }

    if len(unique_annotations) > 1:

        conflicting_groups += 1

        print(f"\nCONFLICT {conflicting_groups}")
        print("-" * 60)

        for split, image, annotations in records:

            print(f"Split: {split}")
            print(f"Image: {image.name}")
            print(f"Potholes: {len(annotations)}")
            print(f"Annotations: {annotations}")
            print()

print("\n========== CONFLICT REPORT ==========")
print(f"Duplicate image groups: {duplicate_groups}")
print(f"Conflicting annotation groups: {conflicting_groups}")
print(f"Matching annotation groups: {duplicate_groups - conflicting_groups}")