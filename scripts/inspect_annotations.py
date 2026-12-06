
from pathlib import Path
from collections import Counter

DATASET = (
    Path(__file__).resolve().parents[1]
    / "datasets/raw/BharatPotHole/BharatPotHole"
)

for split in ["train", "valid", "test"]:

    counts = Counter()

    for label in (DATASET / split / "labels").glob("*.txt"):

        for line in label.read_text().splitlines():

            if line.strip():
                counts[len(line.split())] += 1

    print(f"\n=== {split.upper()} ===")

    for length, count in sorted(counts.items()):
        print(f"{length} values: {count} annotations")
