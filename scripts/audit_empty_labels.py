
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
import random
import csv
import math


ROOT = Path(__file__).resolve().parents[1]

DATASET = (
    ROOT / "datasets/processed/BharatPotHole_clean"
)

OUTPUT = ROOT / "outputs/dataset_audit/empty_labels"

SPLITS = ["train", "valid", "test"]

EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp"
}

SAMPLE_SIZE = 100
SEED = 42

COLUMNS = 4
ROWS = 4

CELL_WIDTH = 320
CELL_HEIGHT = 350

IMAGES_PER_SHEET = COLUMNS * ROWS


def collect_empty_images(split):

    images_dir = DATASET / split / "images"
    labels_dir = DATASET / split / "labels"

    empty_images = []

    for image_path in sorted(images_dir.iterdir()):

        if image_path.suffix.lower() not in EXTENSIONS:
            continue

        label_path = (
            labels_dir / f"{image_path.stem}.txt"
        )

        if not label_path.exists():
            raise FileNotFoundError(label_path)

        if not label_path.read_text().strip():
            empty_images.append(image_path)

    return empty_images


def create_contact_sheet(records, output_path):

    sheet = Image.new(
        "RGB",
        (
            COLUMNS * CELL_WIDTH,
            ROWS * CELL_HEIGHT
        ),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for index, record in enumerate(records):

        row = index // COLUMNS
        col = index % COLUMNS

        x = col * CELL_WIDTH
        y = row * CELL_HEIGHT

        with Image.open(record["path"]) as img:

            img = ImageOps.contain(
                img.convert("RGB"),
                (CELL_WIDTH - 10, CELL_HEIGHT - 30)
            )

            image_x = x + (CELL_WIDTH - img.width) // 2

            sheet.paste(
                img,
                (image_x, y + 5)
            )

        draw.text(
            (x + 10, y + CELL_HEIGHT - 20),
            record["audit_id"],
            fill="black"
        )

    sheet.save(output_path, quality=95)


def audit_split(split):

    split_output = OUTPUT / split

    split_output.mkdir(
        parents=True,
        exist_ok=True
    )

    empty_images = collect_empty_images(split)

    rng = random.Random(SEED)

    selected = rng.sample(
        empty_images,
        min(SAMPLE_SIZE, len(empty_images))
    )

    records = []

    for index, path in enumerate(selected, start=1):

        records.append({
            "audit_id": f"{split}_{index:03d}",
            "path": path
        })

    sheet_count = math.ceil(
        len(records) / IMAGES_PER_SHEET
    )

    for sheet_index in range(sheet_count):

        start = sheet_index * IMAGES_PER_SHEET

        end = start + IMAGES_PER_SHEET

        create_contact_sheet(
            records[start:end],
            split_output /
            f"sheet_{sheet_index + 1:02d}.jpg"
        )

    csv_path = split_output / "audit_manifest.csv"

    with csv_path.open("w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "audit_id",
            "image_path",
            "classification",
            "notes"
        ])

        for record in records:

            writer.writerow([
                record["audit_id"],
                str(
                    record["path"].relative_to(DATASET)
                ),
                "",
                ""
            ])

    print(f"\nSPLIT: {split.upper()}")

    print("Total empty labels:", len(empty_images))
    print("Selected images:", len(records))
    print("Contact sheets:", sheet_count)
    print("Manifest:", csv_path)


def main():

    print("========== EMPTY LABEL AUDIT ==========")

    print("Dataset:", DATASET)
    print("Sample size per split:", SAMPLE_SIZE)
    print("Random seed:", SEED)

    for split in SPLITS:

        audit_split(split)

    print("\nOutput directory:", OUTPUT)

    print("\n========== AUDIT COMPLETED ==========")


if __name__ == "__main__":
    main()
