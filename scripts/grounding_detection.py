from pathlib import Path
import time
import cv2
import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection
)

# ================= CONFIGURATION =================

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "inputs/images"
OUTPUT = ROOT / "outputs/final/grounding_detection"

OUTPUT.mkdir(parents=True, exist_ok=True)

MODEL_ID = "IDEA-Research/grounding-dino-tiny"

DEVICE = "cpu"

BOX_THRESHOLD = 0.25
TEXT_THRESHOLD = 0.20

PROMPT = (
    "pothole. water-filled pothole. "
    "road cavity. hole in asphalt."
)

# ================= LOAD MODEL =================

print("Loading Grounding DINO...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

model = AutoModelForZeroShotObjectDetection.from_pretrained(
    MODEL_ID
).to(DEVICE)

model.eval()

print("Model loaded successfully.")

# ================= DETECTION =================

def detect(frame):

    start = time.perf_counter()

    image = Image.fromarray(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    )

    inputs = processor(
        images=image,
        text=PROMPT,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.inference_mode():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD,
        target_sizes=[(image.height, image.width)]
    )[0]

    boxes = results["boxes"].cpu()
    scores = results["scores"].cpu()

    # Remove overlapping detections
    from torchvision.ops import nms

    keep = nms(boxes, scores, 0.4)

    count = 0

    for i in keep.tolist():

        x1, y1, x2, y2 = map(
            int, boxes[i].tolist()
        )

        confidence = float(scores[i])

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(frame.shape[1] - 1, x2)
        y2 = min(frame.shape[0] - 1, y2)

        if x2 <= x1 or y2 <= y1:
            continue

        color = (0, 255, 0)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

        label = f"Pothole {confidence:.2f}"

        (tw, th), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            2
        )

        label_y = max(th + 8, y1)

        cv2.rectangle(
            frame,
            (x1, label_y - th - 8),
            (x1 + tw + 8, label_y),
            color,
            -1
        )

        cv2.putText(
            frame,
            label,
            (x1 + 4, label_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2
        )

        count += 1

    latency = (
        time.perf_counter() - start
    ) * 1000

    return frame, count, latency


# ================= MAIN =================

def main():

    print("\n========== POTHOLE DETECTION ==========")
    print("Model:", MODEL_ID)
    print("Device:", DEVICE)
    print("Prompt:", PROMPT)

    for path in sorted(INPUT.iterdir()):

        if path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png", ".webp"
        ]:
            continue

        frame = cv2.imread(str(path))

        if frame is None:
            continue

        result, count, latency = detect(frame)

        cv2.imwrite(
            str(OUTPUT / path.name),
            result
        )

        print(
            f"{path.name} | "
            f"Detections: {count} | "
            f"Latency: {latency:.2f} ms"
        )

    print("\nResults saved to:", OUTPUT)


if __name__ == "__main__":
    main()