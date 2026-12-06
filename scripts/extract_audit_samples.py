
from pathlib import Path
import csv
import shutil

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datasets/processed/BharatPotHole_clean"

AUDIT = ROOT / "outputs/dataset_audit/empty_labels"

OUTPUT = ROOT / "outputs/dataset_audit/full_resolution_samples"

SPLITS = ["train", "valid", "test"]


def main():

    total = 0

    print("========== SAMPLE EXTRACTION ==========")

    for split in SPLITS:

        manifest = AUDIT / split / "audit_manifest.csv"

        destination = OUTPUT / split

        destination.mkdir(parents=True, exist_ok=True)

        count = 0

        with manifest.open(newline="") as file:

            reader = csv.DictReader(file)

            for row in reader:

                source = DATASET / row["image_path"]

                if not source.exists():
                    raise FileNotFoundError(source)

                target = destination / (
                    row["audit_id"] + source.suffix
                )

                shutil.copy2(source, target)

                count += 1

        total += count

        print(f"{split}: {count} images extracted")

    print("Total extracted:", total)
    print("Output:", OUTPUT)

    print("========== EXTRACTION COMPLETED ==========")


if __name__ == "__main__":
    main()
