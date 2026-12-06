
import argparse
import time
import csv
from pathlib import Path

import cv2
import numpy as np

from combined_inference import (
    load_models,
    detect,
    fuse_boxes,
    remove_duplicates,
    draw_results
)

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "inputs/videos"
OUTPUT = ROOT / "outputs/final/video_detection"

OUTPUT.mkdir(parents=True, exist_ok=True)

VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv"
}


def process_video(path, models, args):

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        print("Unable to open:", path)
        return

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if source_fps <= 0:
        source_fps = 25.0

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    output_fps = source_fps / args.stride

    output_path = OUTPUT / (
        path.stem + "_detected.mp4"
    )

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        output_fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            "Unable to create output video"
        )

    csv_path = OUTPUT / (
        path.stem + "_metrics.csv"
    )

    frame_number = 0
    processed_frames = 0
    total_detections = 0

    latencies = []

    print("\n========== VIDEO INFORMATION ==========")
    print("Video:", path.name)
    print("Resolution:", width, "x", height)
    print("Source FPS:", source_fps)
    print("Total frames:", total_frames)
    print("Frame stride:", args.stride)
    print("Output FPS:", output_fps)
    print()

    try:

        with open(csv_path, "w", newline="") as file:

            logger = csv.writer(file)

            logger.writerow([
                "frame",
                "timestamp_seconds",
                "detections",
                "latency_ms",
                "processing_fps"
            ])

            while True:

                success, frame = cap.read()

                if not success:
                    break

                frame_number += 1

                if (frame_number - 1) % args.stride:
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

                result = draw_results(
                    frame,
                    final
                )

                latency = (
                    time.perf_counter() - start
                ) * 1000

                processing_fps = (
                    1000 / max(latency, 0.001)
                )

                count = len(final)

                processed_frames += 1
                total_detections += count

                latencies.append(latency)

                timestamp = (
                    frame_number - 1
                ) / source_fps

                cv2.putText(
                    result,
                    f"Potholes: {count}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    result,
                    f"Processing FPS: {processing_fps:.2f}",
                    (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                writer.write(result)

                logger.writerow([
                    frame_number,
                    round(timestamp, 3),
                    count,
                    round(latency, 2),
                    round(processing_fps, 2)
                ])

                print(
                    f"Frame {frame_number}/{total_frames} | "
                    f"Detections: {count} | "
                    f"Latency: {latency:.2f} ms"
                )

                if args.show:

                    cv2.imshow(
                        "Pothole Detection",
                        result
                    )

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

    finally:

        cap.release()
        writer.release()

        if args.show:
            cv2.destroyAllWindows()

    print("\n========== VIDEO SUMMARY ==========")

    print("Processed frames:", processed_frames)

    print(
        "Total frame-level detections:",
        total_detections
    )

    if latencies:

        average = float(np.mean(latencies))

        print(
            f"Average latency: {average:.2f} ms"
        )

        print(
            f"Processing FPS: {1000 / average:.2f}"
        )

    print("Output video:", output_path)
    print("Metrics CSV:", csv_path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        default="mps"
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=["custom", "rdd", "mine"],
        default=["custom", "rdd", "mine"]
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=5
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=None
    )

    parser.add_argument(
        "--show",
        action="store_true"
    )

    args = parser.parse_args()

    if args.stride < 1:
        parser.error("--stride must be at least 1")

    if args.conf is not None:
        if not 0 < args.conf <= 1:
            parser.error("--conf must be between 0 and 1")

    videos = sorted(
        p for p in INPUT.iterdir()
        if p.suffix.lower() in VIDEO_EXTENSIONS
    )

    if not videos:
        print("No videos found in:", INPUT)
        return

    models = load_models(args.models)

    for path in videos:

        process_video(
            path,
            models,
            args
        )


if __name__ == "__main__":
    main()
