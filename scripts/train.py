
from pathlib import Path
from ultralytics import YOLO
import torch

ROOT = Path(__file__).resolve().parents[1]

DATASET = (
    ROOT / "datasets/processed/BharatPotHole_clean/data.yaml"
)

OUTPUT = ROOT / "outputs/training"


def main():

    if not DATASET.exists():
        raise FileNotFoundError(DATASET)

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS GPU is not available")

    print("========== TRAINING CONFIGURATION ==========")
    print("Model: YOLOv8n")
    print("Dataset:", DATASET)
    print("Device: MPS")
    print("Epochs: 50")
    print("Batch size: 8")
    print("Image size: 640")

    # Load pretrained model
    model = YOLO("yolov8n.pt")

    # Train the model
    model.train(
        data=str(DATASET),
        epochs=50,
        imgsz=640,
        batch=8,
        device="mps",
        workers=0,
        optimizer="auto",
        patience=15,
        seed=42,
        project=str(OUTPUT),
        name="yolov8n_pothole_v1",
        pretrained=True,
        plots=True,
        save=True,
        cache=False,
        amp=False
    )

    print("\n========== TRAINING COMPLETED ==========")


if __name__ == "__main__":
    main()

