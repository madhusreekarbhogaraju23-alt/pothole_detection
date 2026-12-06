from pathlib import Path
from collections import defaultdict
import re

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datasets/processed/BharatPotHole"

SPLITS = ["train", "valid", "test"]

video_groups = defaultdict(lambda: defaultdict(int))
unrecognised = []

for split in SPLITS:

    image_dir = DATASET / split / "images"

    for image in image_dir.iterdir():

        if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        # Extract recording name before the frame number
        match = re.match(r"^(.+?)_frame_\d+", image.stem)

        if not match:
            unrecognised.append(image.name)
            continue

        video_id = match.group(1)

        video_groups[video_id][split] += 1


overlapping_videos = {
    video: splits
    for video, splits in video_groups.items()
    if len(splits) > 1
}

print("\n========== DATA LEAKAGE REPORT ==========")

print(f"Identified recording groups: {len(video_groups)}")
print(f"Overlapping groups: {len(overlapping_videos)}")
print(f"Unrecognised filenames: {len(unrecognised)}")

print("\nOverlapping recording groups:")

for video, splits in overlapping_videos.items():
    print(f"{video}: {dict(splits)}")

affected_images = sum(
    sum(splits.values())
    for splits in overlapping_videos.values()
)

print(f"\nImages in overlapping groups: {affected_images}")

if unrecognised:
    print("\nUnrecognised filename examples:")
    for name in unrecognised[:10]:
        print(name)
