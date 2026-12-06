
from pathlib import Path
from collections import Counter
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]

DATASET = (
    ROOT / "datasets/processed/BharatPotHole_clean"
)

IMAGE_SIZE = 640


def analyse_split(split):

    labels_dir = DATASET / split / "labels"

    widths = []
    heights = []
    areas = []

    categories = Counter()

    total_images = 0
    empty_labels = 0

    for label_file in sorted(labels_dir.glob("*.txt")):

        total_images += 1

        lines = label_file.read_text().strip().splitlines()

        if not lines:
            empty_labels += 1
            continue

        for line in lines:

            values = line.split()

            if len(values) != 5:
                raise ValueError(
                    f"Invalid annotation: {label_file}"
                )

            _, x, y, w, h = map(float, values)

            width = w * IMAGE_SIZE
            height = h * IMAGE_SIZE

            area = width * height

            widths.append(width)
            heights.append(height)
            areas.append(area)

            # COCO-inspired area thresholds,
            # applied to a hypothetical 640x640 image.
            if area < 32 ** 2:
                categories["Small"] += 1

            elif area < 96 ** 2:
                categories["Medium"] += 1

            else:
                categories["Large"] += 1

            if height < 8:
                categories["Height below 8px"] += 1

            if width < 8:
                categories["Width below 8px"] += 1

    total_boxes = len(areas)

    print(f"\n{'=' * 45}")
    print(f"SPLIT: {split.upper()}")
    print(f"{'=' * 45}")

    print("Total images:", total_images)
    print("Empty labels:", empty_labels)
    print("Total bounding boxes:", total_boxes)

    if not total_boxes:
        return

    print("\nBOUNDING BOX WIDTH")
    print(f"Minimum: {min(widths):.2f}px")
    print(f"Maximum: {max(widths):.2f}px")
    print(f"Mean: {mean(widths):.2f}px")
    print(f"Median: {median(widths):.2f}px")

    print("\nBOUNDING BOX HEIGHT")
    print(f"Minimum: {min(heights):.2f}px")
    print(f"Maximum: {max(heights):.2f}px")
    print(f"Mean: {mean(heights):.2f}px")
    print(f"Median: {median(heights):.2f}px")

    print("\nOBJECT SIZE DISTRIBUTION")

    for category in [
        "Small",
        "Medium",
        "Large",
        "Height below 8px",
        "Width below 8px"
    ]:

        count = categories[category]
        percentage = count / total_boxes * 100

        print(
            f"{category}: "
            f"{count} ({percentage:.2f}%)"
        )


def main():

    print("========== BOUNDING BOX AUDIT ==========")
    print("Dataset:", DATASET)
    print("Reference image size:", IMAGE_SIZE)

    for split in ["train", "valid", "test"]:
        analyse_split(split)

    print("\n========== AUDIT COMPLETED ==========")


if __name__ == "__main__":
    main()
