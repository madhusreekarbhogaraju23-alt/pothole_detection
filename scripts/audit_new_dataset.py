
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets/pothole_india"

print("========== DATASET CONFIGURATION ==========")
print((DATASET / "data.yaml").read_text())

for split in ["train", "valid", "val", "test"]:

    candidates = [
        DATASET / split / "labels",
        DATASET / "labels" / split
    ]

    label_dir = next(
        (p for p in candidates if p.exists()), None
    )

    if label_dir is None:
        continue

    labels = list(label_dir.glob("*.txt"))

    positive = 0
    negative = 0
    boxes = 0
    classes = {}

    for label in labels:

        lines = [
            line for line in label.read_text().splitlines()
            if line.strip()
        ]

        if lines:
            positive += 1
            boxes += len(lines)

            for line in lines:
                class_id = line.split()[0]
                classes[class_id] = classes.get(class_id, 0) + 1
        else:
            negative += 1

    total = len(labels)

    print(f"\n========== {split.upper()} ==========")
    print("Total label files:", total)
    print("Annotated images:", positive)
    print("Empty labels:", negative)
    print("Total bounding boxes:", boxes)
    print("Class distribution:", classes)

    if total:
        print(f"Positive ratio: {positive / total:.2%}")
        print(f"Negative ratio: {negative / total:.2%}")
