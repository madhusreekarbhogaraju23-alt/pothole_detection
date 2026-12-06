
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "outputs/training/yolov8n_pothole_v1/weights/best.pt"
)

IMAGE_PATH = ROOT / "inputs/images/pothole_test.jpg"

OUTPUT_PATH = ROOT / "outputs/predictions"


def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(IMAGE_PATH)

    # Load our trained model
    model = YOLO(str(MODEL_PATH))

    # Perform inference
    results = model.predict(
        source=str(IMAGE_PATH),
        imgsz=640,
        conf=0.05,
        iou=0.45,
        device="mps",
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(OUTPUT_PATH),
        name="image_test_v1",
        exist_ok=True
    )

    print("\n========== DETECTION REPORT ==========")

    for result in results:

        boxes = result.boxes

        print("Potholes detected:", len(boxes))

        for i, box in enumerate(boxes, start=1):

            confidence = float(box.conf.item())
            coordinates = box.xyxy[0].tolist()

            print(f"\nDetection {i}")
            print(f"Confidence: {confidence:.2%}")
            print("Bounding box:", coordinates)

    print("\nResults saved to:")
    print(OUTPUT_PATH / "image_test_low_conf")


if __name__ == "__main__":
    main()
