
from pathlib import Path
from collections import Counter
from statistics import median
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

DATASET = (
    ROOT / "datasets/processed/BharatPotHole_clean"
)

RESOLUTIONS = [640, 960, 1280]

EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp"
}


def analyse_split(split):

    images_dir = DATASET / split / "images"
    labels_dir = DATASET / split / "labels"

    dimensions = Counter()
    original_widths = []
    original_heights = []

    stats = {
        size: {
            "widths": [],
            "heights": [],
            "small": 0,
            "tiny_height": 0,
            "tiny_width": 0
        }
        for size in RESOLUTIONS
    }

    image_count = 0

    for image_path in sorted(images_dir.iterdir()):

        if image_path.suffix.lower() not in EXTENSIONS:
            continue

        with Image.open(image_path) as img:
            width, height = img.size

        image_count += 1

        dimensions[(width, height)] += 1

        original_widths.append(width)
        original_heights.append(height)

        label_path = (
            labels_dir / f"{image_path.stem}.txt"
        )

        if not label_path.exists():
            raise FileNotFoundError(label_path)

        lines = label_path.read_text().splitlines()

        for line in lines:

            if not line.strip():
                continue

            _, x, y, w, h = map(float, line.split())

            original_box_width = w * width
            original_box_height = h * height

            for size in RESOLUTIONS:

                # Preserve original aspect ratio
                scale = min(
                    size / width,
                    size / height
                )

                box_width = original_box_width * scale
                box_height = original_box_height * scale

                area = box_width * box_height

                stats[size]["widths"].append(box_width)
                stats[size]["heights"].append(box_height)

                if area < 32 ** 2:
                    stats[size]["small"] += 1

                if box_height < 8:
                    stats[size]["tiny_height"] += 1

                if box_width < 8:
                    stats[size]["tiny_width"] += 1

    print("\n" + "=" * 50)
    print("SPLIT:", split.upper())
    print("=" * 50)

    print("Total images:", image_count)
    print("Unique resolutions:", len(dimensions))

    print("\nORIGINAL IMAGE DIMENSIONS")

    print("Minimum width:", min(original_widths))
    print("Maximum width:", max(original_widths))
    print("Median width:", median(original_widths))

    print("Minimum height:", min(original_heights))
    print("Maximum height:", max(original_heights))
    print("Median height:", median(original_heights))

    print("\nMOST COMMON RESOLUTIONS")

    for (w, h), count in dimensions.most_common(10):

        percentage = count / image_count * 100

        print(
            f"{w}x{h}: "
            f"{count} images ({percentage:.2f}%)"
        )

    for size in RESOLUTIONS:

        data = stats[size]
        total = len(data["widths"])

        if total == 0:
            continue

        print(f"\nRESIZED INPUT: {size}")

        print("Total boxes:", total)

        print(
            f"Median box width: "
            f"{median(data['widths']):.2f}px"
        )

        print(
            f"Median box height: "
            f"{median(data['heights']):.2f}px"
        )

        for key, label in [
            ("small", "Small objects"),
            ("tiny_height", "Height below 8px"),
            ("tiny_width", "Width below 8px")
        ]:

            count = data[key]
            percentage = count / total * 100

            print(
                f"{label}: "
                f"{count} ({percentage:.2f}%)"
            )


def main():

    print("========== IMAGE RESOLUTION AUDIT ==========")

    print("Dataset:", DATASET)

    for split in ["train", "valid", "test"]:
        analyse_split(split)

    print("\n========== AUDIT COMPLETED ==========")


if __name__ == "__main__":
    main()
