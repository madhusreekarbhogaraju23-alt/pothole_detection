
from pathlib import Path
from collections import Counter
from itertools import combinations
import csv

from PIL import Image
import imagehash


ROOT = Path(__file__).resolve().parents[1]

DATASET = (
    ROOT / "datasets/processed/BharatPotHole_clean"
)

OUTPUT = ROOT / "outputs/dataset_audit"

SPLITS = ["train", "valid", "test"]

EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp"
}

HASH_SIZE = 8

SIMILARITY_THRESHOLD = 5

MAX_SAVED_PAIRS = 10000


def collect_hashes():

    records = []

    for split in SPLITS:

        images_dir = DATASET / split / "images"

        images = sorted(
            p for p in images_dir.iterdir()
            if p.suffix.lower() in EXTENSIONS
        )

        print(
            f"\nGenerating hashes for "
            f"{split}: {len(images)} images"
        )

        for index, path in enumerate(images, start=1):

            with Image.open(path) as img:

                fingerprint = imagehash.phash(
                    img,
                    hash_size=HASH_SIZE
                )

            records.append({
                "split": split,
                "path": str(path.relative_to(DATASET)),
                "hash": int(str(fingerprint), 16)
            })

            if index % 500 == 0:

                print(
                    f"Processed {index}/{len(images)}"
                )

    return records


def analyse_similarity(records):

    pair_counts = Counter()
    distance_counts = Counter()

    similar_images = {
        split: set() for split in SPLITS
    }

    cross_split_images = {
        split: set() for split in SPLITS
    }

    total_similar_pairs = 0
    saved_pairs = 0

    output_file = OUTPUT / "similar_image_pairs.csv"

    total = len(records)

    comparisons = total * (total - 1) // 2

    print("\n========== SIMILARITY ANALYSIS ==========")

    print("Total images:", total)
    print("Total possible comparisons:", comparisons)
    print("Hamming threshold:", SIMILARITY_THRESHOLD)

    with output_file.open("w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "split_1",
            "image_1",
            "split_2",
            "image_2",
            "hamming_distance"
        ])

        for index, (a, b) in enumerate(
            combinations(records, 2),
            start=1
        ):

            distance = (
                a["hash"] ^ b["hash"]
            ).bit_count()

            if distance <= SIMILARITY_THRESHOLD:

                total_similar_pairs += 1

                key = tuple(sorted([
                    a["split"],
                    b["split"]
                ]))

                pair_counts[key] += 1
                distance_counts[distance] += 1

                similar_images[a["split"]].add(
                    a["path"]
                )

                similar_images[b["split"]].add(
                    b["path"]
                )

                if a["split"] != b["split"]:

                    cross_split_images[a["split"]].add(
                        a["path"]
                    )

                    cross_split_images[b["split"]].add(
                        b["path"]
                    )

                if saved_pairs < MAX_SAVED_PAIRS:

                    writer.writerow([
                        a["split"],
                        a["path"],
                        b["split"],
                        b["path"],
                        distance
                    ])

                    saved_pairs += 1

            if index % 5000000 == 0:

                print(
                    f"Compared "
                    f"{index:,}/{comparisons:,} pairs"
                )

    print("\n========== AUDIT RESULTS ==========")

    print("Total similar pairs:", total_similar_pairs)

    print("\nSIMILAR PAIRS BY SPLIT")

    for (a, b), count in sorted(pair_counts.items()):

        print(f"{a} <-> {b}: {count}")

    print("\nHAMMING DISTANCE DISTRIBUTION")

    for distance in range(SIMILARITY_THRESHOLD + 1):

        print(
            f"Distance {distance}: "
            f"{distance_counts[distance]} pairs"
        )

    split_totals = Counter(
        r["split"] for r in records
    )

    print("\nIMAGES WITH SIMILAR MATCHES")

    for split in SPLITS:

        count = len(similar_images[split])

        percentage = (
            count / split_totals[split] * 100
        )

        print(
            f"{split}: "
            f"{count} ({percentage:.2f}%)"
        )

    print("\nIMAGES WITH CROSS-SPLIT MATCHES")

    for split in SPLITS:

        count = len(cross_split_images[split])

        percentage = (
            count / split_totals[split] * 100
        )

        print(
            f"{split}: "
            f"{count} ({percentage:.2f}%)"
        )

    print("\nSaved pairs:", saved_pairs)

    print("CSV report:", output_file)


def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("========== VISUAL SIMILARITY AUDIT ==========")

    records = collect_hashes()

    analyse_similarity(records)

    print("\n========== AUDIT COMPLETED ==========")


if __name__ == "__main__":
    main()
