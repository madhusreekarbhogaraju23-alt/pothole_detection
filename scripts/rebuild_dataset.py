
from pathlib import Path
from collections import defaultdict
import hashlib
import shutil
import random
import re
import csv
import yaml

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "datasets/processed/BharatPotHole"
DESTINATION = ROOT / "datasets/processed/BharatPotHole_clean"

SPLITS = ["train", "valid", "test"]

RATIOS = {
    "train": 0.7,
    "valid": 0.2,
    "test": 0.1
}

SEED = 42
TOLERANCE = 0.001

random.seed(SEED)

if DESTINATION.exists():
    raise SystemExit(
        "Destination already exists. Inspect it first."
    )

groups = defaultdict(list)
seen_hashes = {}
parents = {}

duplicates_removed = 0
minor_conflicts = 0
quarantined_images = 0
quarantined_hashes = set()

# ==========================================
# UNION-FIND FUNCTIONS
# ==========================================

def find(group):

    parents.setdefault(group, group)

    if parents[group] != group:
        parents[group] = find(parents[group])

    return parents[group]


def union(a, b):

    parents[find(b)] = find(a)


# ==========================================
# ANNOTATION COMPARISON
# ==========================================

def annotations_match(a, b):

    if len(a) != len(b):
        return False

    return all(
        len(box_a) == len(box_b) == 5
        and box_a[0] == box_b[0]
        and all(
            abs(x - y) <= TOLERANCE
            for x, y in zip(box_a[1:], box_b[1:])
        )
        for box_a, box_b in zip(a, b)
    )


# ==========================================
# STEP 1: COLLECT IMAGES AND LABELS
# ==========================================

for split in SPLITS:

    print(f"Reading {split} dataset...")

    image_dir = SOURCE / split / "images"
    label_dir = SOURCE / split / "labels"

    for image in sorted(image_dir.iterdir()):

        if image.suffix.lower() not in {
            ".jpg", ".jpeg", ".png"
        }:
            continue

        label = label_dir / f"{image.stem}.txt"

        if not label.exists():
            raise SystemExit(
                f"Missing label: {image}"
            )

        # Extract recording identifier
        match = re.match(
            r"^(.+?)_frame_\d+",
            image.stem
        )

        if not match:
            raise SystemExit(
                f"Unknown recording: {image.name}"
            )

        video_id = match.group(1)

        find(video_id)

        # Merge numbered variants of Signal recordings
        if video_id.startswith("signal-"):
            base_id = re.sub(r"_\d+$", "", video_id)
            union(video_id, base_id)

        # Generate SHA-256 image hash
        image_hash = hashlib.sha256(
            image.read_bytes()
        ).hexdigest()

        # Read and normalise annotations
        annotations = tuple(sorted(
            tuple(map(float, line.split()))
            for line in label.read_text().splitlines()
            if line.strip()
        ))

        # Check whether the image already exists
        if image_hash in seen_hashes:

            previous_group, previous_annotations = (
                seen_hashes[image_hash]
            )

            # Connect related recording groups
            union(video_id, previous_group)

            # Handle annotation differences
            if annotations != previous_annotations:

                if annotations_match(
                    annotations,
                    previous_annotations
                ):

                    minor_conflicts += 1

                    print(
                        f"Minor conflict resolved: "
                        f"{image.name}"
                    )

                else:

                    quarantined_hashes.add(image_hash)

                    print(
                        f"Major conflict quarantined: "
                        f"{image.name}"
                    )

            duplicates_removed += 1

            continue

        # Register unique image
        seen_hashes[image_hash] = (
            video_id,
            annotations
        )

        groups[video_id].append(
            (image, label, image_hash)
        )


# ==========================================
# STEP 2: EXCLUDE MAJOR CONFLICTS
# ==========================================

print("\nRemoving quarantined images...")

quarantine_manifest = []

for group in groups:

    retained = []

    for image, label, image_hash in groups[group]:

        if image_hash in quarantined_hashes:

            quarantined_images += 1

            quarantine_manifest.append([
                str(image.relative_to(SOURCE)),
                str(label.relative_to(SOURCE)),
                image_hash,
                "Conflicting annotations"
            ])

        else:

            retained.append((image, label))

    groups[group] = retained


# ==========================================
# STEP 3: MERGE CONNECTED RECORDING GROUPS
# ==========================================

merged_groups = defaultdict(list)

for video_id, files in groups.items():

    if files:
        merged_groups[find(video_id)].extend(files)

total_images = sum(
    len(files)
    for files in merged_groups.values()
)

if total_images == 0:
    raise SystemExit("No usable images found.")

targets = {
    split: total_images * RATIOS[split]
    for split in SPLITS
}

counts = {
    split: 0
    for split in SPLITS
}

assignments = {
    split: []
    for split in SPLITS
}

group_ids = sorted(merged_groups)

random.shuffle(group_ids)

# Allocate larger recording groups first
group_ids.sort(
    key=lambda group: len(merged_groups[group]),
    reverse=True
)


# ==========================================
# STEP 4: GROUP-BASED SPLITTING
# ==========================================

for group in group_ids:

    split = max(
        SPLITS,
        key=lambda s: targets[s] - counts[s]
    )

    assignments[split].append(group)

    counts[split] += len(
        merged_groups[group]
    )

if any(counts[split] == 0 for split in SPLITS):
    raise SystemExit("One or more dataset splits are empty.")


# ==========================================
# STEP 5: CHECK FILENAME COLLISIONS
# ==========================================

for split in SPLITS:

    names = set()

    for group in assignments[split]:

        for image, label in merged_groups[group]:

            if image.stem in names:

                raise SystemExit(
                    f"Filename collision: {image.stem}"
                )

            names.add(image.stem)


# ==========================================
# STEP 6: CREATE THE CLEAN DATASET
# ==========================================

manifest = []

positive_counts = {
    split: 0 for split in SPLITS
}

negative_counts = {
    split: 0 for split in SPLITS
}

box_counts = {
    split: 0 for split in SPLITS
}

for split in SPLITS:

    image_dir = DESTINATION / split / "images"
    label_dir = DESTINATION / split / "labels"

    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)

    print(f"Creating {split} split...")

    for group in assignments[split]:

        for image, label in merged_groups[group]:

            # Copy image and corresponding label
            shutil.copy2(
                image,
                image_dir / image.name
            )

            shutil.copy2(
                label,
                label_dir / label.name
            )

            # Count annotations
            annotations = [
                line
                for line in label.read_text().splitlines()
                if line.strip()
            ]

            if annotations:
                positive_counts[split] += 1
            else:
                negative_counts[split] += 1

            box_counts[split] += len(annotations)

            manifest.append([
                str(image.relative_to(SOURCE)),
                group,
                split,
                image.name
            ])


# ==========================================
# STEP 7: GENERATE DATA.YAML
# ==========================================

config = {
    "path": str(DESTINATION),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": 1,
    "names": ["pothole"]
}

with open(DESTINATION / "data.yaml", "w") as file:

    yaml.safe_dump(
        config,
        file,
        sort_keys=False
    )


# ==========================================
# STEP 8: SAVE SPLIT MANIFEST
# ==========================================

with open(
    DESTINATION / "split_manifest.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "source_image",
        "recording_group",
        "new_split",
        "filename"
    ])

    writer.writerows(manifest)


# ==========================================
# STEP 9: SAVE QUARANTINE MANIFEST
# ==========================================

with open(
    DESTINATION / "quarantine_manifest.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "representative_image",
        "representative_label",
        "sha256",
        "reason"
    ])

    writer.writerows(quarantine_manifest)


# ==========================================
# STEP 10: GENERATE FINAL REPORT
# ==========================================

original_images = (
    total_images
    + duplicates_removed
    + quarantined_images
)

print("\n========== DATASET REBUILD REPORT ==========")

print(f"Original images: {original_images}")
print(f"Exact duplicate copies removed: {duplicates_removed}")
print(f"Minor conflicts resolved: {minor_conflicts}")
print(f"Quarantined unique images: {quarantined_images}")
print(f"Final unique images: {total_images}")
print(f"Recording groups: {len(merged_groups)}")

for split in SPLITS:

    percentage = (
        counts[split] / total_images * 100
    )

    print(f"\n========== {split.upper()} ==========")

    print(f"Images: {counts[split]}")
    print(f"Recording groups: {len(assignments[split])}")
    print(f"Percentage: {percentage:.2f}%")
    print(f"Images with annotations: {positive_counts[split]}")
    print(f"Images without annotations: {negative_counts[split]}")
    print(f"Bounding boxes: {box_counts[split]}")

print("\n========== FINAL SUMMARY ==========")

print(f"Total images: {total_images}")
print(f"Total annotated images: {sum(positive_counts.values())}")
print(f"Total unannotated images: {sum(negative_counts.values())}")
print(f"Total bounding boxes: {sum(box_counts.values())}")

print("\nDataset rebuilt successfully!")
print(f"Location: {DESTINATION}")

