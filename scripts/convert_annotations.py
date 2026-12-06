
from pathlib import Path
import shutil
import math
import yaml

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "datasets/raw/BharatPotHole/BharatPotHole"
DESTINATION = ROOT / "datasets/processed/BharatPotHole"

SPLITS = ["train", "valid", "test"]

existing_boxes = 0
converted_polygons = 0
errors = []


def convert_polygon(coordinates):

    x = coordinates[0::2]
    y = coordinates[1::2]

    x_min = min(x)
    x_max = max(x)

    y_min = min(y)
    y_max = max(y)

    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2

    width = x_max - x_min
    height = y_max - y_min

    return x_center, y_center, width, height


def valid_box(box):

    x, y, w, h = box
    tolerance = 0.000001

    return (
        all(math.isfinite(v) and 0 <= v <= 1 for v in box)
        and w > 0
        and h > 0
        and x - w / 2 >= -tolerance
        and y - h / 2 >= -tolerance
        and x + w / 2 <= 1 + tolerance
        and y + h / 2 <= 1 + tolerance
    )


# Prevent accidental overwriting
if DESTINATION.exists():
    raise SystemExit("Destination already exists. Inspect it first.")

# Validate and prepare annotations before copying
prepared_labels = {}

for split in SPLITS:

    print(f"Processing {split} annotations...")

    source_labels = SOURCE / split / "labels"

    for label in source_labels.glob("*.txt"):

        new_lines = []

        for number, line in enumerate(
            label.read_text().splitlines(), start=1
        ):

            if not line.strip():
                continue

            values = line.split()

            try:
                class_id = int(values[0])
                coordinates = list(map(float, values[1:]))

                if class_id != 0:
                    raise ValueError("Invalid class ID")

                if not all(
                    math.isfinite(v) and 0 <= v <= 1
                    for v in coordinates
                ):
                    raise ValueError("Invalid coordinates")

                if len(values) == 5:

                    box = coordinates
                    annotation_type = "box"

                elif len(coordinates) >= 6 and len(coordinates) % 2 == 0:

                    box = convert_polygon(coordinates)
                    annotation_type = "polygon"

                else:
                    raise ValueError("Unknown annotation format")

                if not valid_box(box):
                    raise ValueError("Invalid bounding box")

                if annotation_type == "box":
                    existing_boxes += 1
                    new_lines.append(line.strip())

                else:
                    converted_polygons += 1
                    new_lines.append(
                        f"{class_id} "
                        + " ".join(f"{v:.10f}" for v in box)
                    )

            except ValueError as error:
                errors.append(f"{label}:{number}: {error}")

        prepared_labels[(split, label.name)] = new_lines


print("\n========== CONVERSION REPORT ==========")
print(f"Existing bounding boxes: {existing_boxes}")
print(f"Converted polygons: {converted_polygons}")
print(f"Total bounding boxes: {existing_boxes + converted_polygons}")
print(f"Errors: {len(errors)}")

if errors:
    for error in errors[:20]:
        print(error)

    raise SystemExit("Conversion stopped. Raw dataset unchanged.")


# Copy images only after successful validation
for split in SPLITS:

    shutil.copytree(
        SOURCE / split / "images",
        DESTINATION / split / "images"
    )

    (DESTINATION / split / "labels").mkdir(
        parents=True, exist_ok=True
    )


# Save standardised annotations
for (split, filename), lines in prepared_labels.items():

    output = DESTINATION / split / "labels" / filename

    output.write_text(
        "\n".join(lines) + ("\n" if lines else "")
    )


# Create corrected dataset configuration
config = {
    "path": str(DESTINATION),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": 1,
    "names": ["pothole"]
}

with open(DESTINATION / "data.yaml", "w") as file:
    yaml.safe_dump(config, file, sort_keys=False)

print("\nConversion completed successfully!")
print(f"Processed dataset: {DESTINATION}")
