
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

# ================= CONFIGURATION =================

MODELS = {
    "custom": ROOT / "models/final/pothole.pt",
    "rdd": ROOT / "models/final/rdd.pt",
    "mine": ROOT / "models/final/pothole_v8s.pt",
}

INPUT = ROOT / "inputs/images"
OUTPUT = ROOT / "outputs/final/improved_fusion"

SCALES = [640, 960]

CONFIDENCE = {
    "custom": 0.25,
    "rdd": 0.25,
    "mine": 0.25,
}

CANDIDATE_CONF = 0.10
FUSION_IOU = 0.45
NMS_IOU = 0.40

MAX_AREA = 0.60
MIN_AREA = 0.00005

FLIP = True

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


# ================= LOAD MODELS =================

def load_models(selected):

    models = []

    for name in selected:

        path = MODELS[name]

        if not path.exists():
            raise FileNotFoundError(path)

        model = YOLO(str(path), task="detect")

        classes = [
            int(i)
            for i, label in model.names.items()
            if "pothole" in str(label).lower()
            or str(label).lower() == "d40"
        ]

        if not classes:
            raise ValueError(
                f"No pothole class found: {model.names}"
            )

        models.append((name, model, classes))

        print(f"Loaded: {name}")
        print(f"Classes: {classes}")
        print(f"Weights: {path}\n")

    return models


# ================= IOU =================

def calculate_iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area_a = (
        (a[2] - a[0]) *
        (a[3] - a[1])
    )

    area_b = (
        (b[2] - b[0]) *
        (b[3] - b[1])
    )

    union = area_a + area_b - intersection

    return intersection / max(union, 1e-9)


# ================= BOX VALIDATION =================

def valid_box(box):

    x1, y1, x2, y2 = box

    width = x2 - x1
    height = y2 - y1

    if width <= 0 or height <= 0:
        return False

    area = width * height

    if area < MIN_AREA:
        return False

    if area > MAX_AREA:
        return False

    return True


# ================= MODEL INFERENCE =================

def detect(frame, models, device, conf_override):

    h, w = frame.shape[:2]

    detections = []

    for name, model, classes in models:

        threshold = (
            CONFIDENCE[name]
            if conf_override is None
            else conf_override
        )

        for size in SCALES:

            orientations = (
                [False, True] if FLIP else [False]
            )

            for flipped in orientations:

                image = (
                    np.ascontiguousarray(frame[:, ::-1])
                    if flipped else frame
                )

                result = model.predict(
                    source=image,
                    imgsz=size,
                    conf=min(CANDIDATE_CONF, threshold),
                    iou=0.50,
                    classes=classes,
                    device=device,
                    verbose=False
                )[0]

                if result.boxes is None:
                    continue

                coordinates = (
                    result.boxes.xyxy.cpu().numpy()
                )

                scores = (
                    result.boxes.conf.cpu().numpy()
                )

                for box, score in zip(
                    coordinates, scores
                ):

                    score = float(score)

                    if score < threshold:
                        continue

                    box = box / np.array(
                        [w, h, w, h]
                    )

                    if flipped:

                        x1, y1, x2, y2 = box

                        box = np.array([
                            1 - x2,
                            y1,
                            1 - x1,
                            y2
                        ])

                    box = np.clip(box, 0, 1)

                    if not valid_box(box):
                        continue

                    detections.append({
                        "box": box,
                        "score": score,
                        "model": name
                    })

    return detections


# ================= BOX FUSION =================

def fuse_boxes(detections):

    detections = sorted(
        detections,
        key=lambda d: d["score"],
        reverse=True
    )

    clusters = []

    for detection in detections:

        best_cluster = None
        best_iou = FUSION_IOU

        for cluster in clusters:

            overlap = calculate_iou(
                detection["box"],
                cluster["box"]
            )

            if overlap > best_iou:

                best_iou = overlap
                best_cluster = cluster

        if best_cluster is None:

            clusters.append({
                "box": detection["box"].copy(),
                "members": [detection],
                "score": detection["score"]
            })

        else:

            best_cluster["members"].append(
                detection
            )

            members = best_cluster["members"]

            boxes = np.array([
                d["box"] for d in members
            ])

            weights = np.array([
                d["score"] for d in members
            ])

            best_cluster["box"] = np.average(
                boxes,
                axis=0,
                weights=weights
            )

            # Preserve strongest original confidence.
            # Missing predictions do not reduce it.

            best_cluster["score"] = max(
                d["score"] for d in members
            )

    return [
        cluster for cluster in clusters
        if valid_box(cluster["box"])
    ]


# ================= DUPLICATE REMOVAL =================

def remove_duplicates(detections):

    detections = sorted(
        detections,
        key=lambda d: d["score"],
        reverse=True
    )

    final = []

    for detection in detections:

        duplicate = any(
            calculate_iou(
                detection["box"],
                kept["box"]
            ) > NMS_IOU
            for kept in final
        )

        if not duplicate:
            final.append(detection)

    return final


# ================= DRAW RESULTS =================

def draw_results(frame, detections):

    output = frame.copy()

    h, w = frame.shape[:2]

    for detection in detections:

        box = detection["box"]
        score = detection["score"]

        x1, y1, x2, y2 = (
            box * np.array([w, h, w, h])
        ).astype(int)

        x2 = min(x2, w - 1)
        y2 = min(y2, h - 1)

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        label = f"Pothole {score:.2f}"

        position = (
            x1,
            max(15, y1 - 5)
        )

        cv2.putText(
            output,
            label,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            3,
            cv2.LINE_AA
        )

        cv2.putText(
            output,
            label,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA
        )

    return output


# ================= MAIN =================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        default="mps"
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS),
        default=list(MODELS)
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=None
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT
    )

    args = parser.parse_args()

    if args.conf is not None:
        if not 0 < args.conf <= 1:
            parser.error("--conf must be between 0 and 1")

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    models = load_models(args.models)

    images = sorted(
        p for p in INPUT.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )

    times = []

    print("\n========== INFERENCE ==========")
    print("Device:", args.device)
    print("Scales:", SCALES)
    print("Models:", args.models)
    print("Flip:", FLIP)
    print()

    for path in images:

        frame = cv2.imread(str(path))

        if frame is None:
            print(f"Cannot read: {path.name}")
            continue

        start = time.perf_counter()

        raw = detect(
            frame,
            models,
            args.device,
            args.conf
        )

        fused = fuse_boxes(raw)

        final = remove_duplicates(fused)

        latency = (
            time.perf_counter() - start
        ) * 1000

        times.append(latency)

        result = draw_results(
            frame,
            final
        )

        saved = cv2.imwrite(
            str(args.output / path.name),
            result
        )

        if not saved:
            raise IOError(f"Failed to save {path.name}")

        print(
            f"{path.name} | "
            f"Raw: {len(raw)} | "
            f"Fused: {len(fused)} | "
            f"Final: {len(final)} | "
            f"Latency: {latency:.2f} ms"
        )

    if times:

        average = np.mean(times)

        print("\n========== SUMMARY ==========")
        print(f"Average latency: {average:.2f} ms")
        print(f"Processing FPS: {1000 / average:.2f}")

    print("\nResults saved to:", args.output)


if __name__ == "__main__":
    main()

