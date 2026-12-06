
import shutil
import time
import json
import tempfile
from pathlib import Path

import onnx
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "custom": ROOT / "models/final/pothole.pt",
    "rdd": ROOT / "models/final/rdd.pt",
    "mine": ROOT / "models/final/pothole_v8s.pt",
}

OUTPUT = ROOT / "models/onnx"

SCALES = [640, 960]

OPSET = 12


def inspect_onnx(path):

    model = onnx.load(str(path))

    onnx.checker.check_model(model)

    print("ONNX validation: PASSED")

    print("\nInputs:")

    for tensor in model.graph.input:

        dimensions = [
            d.dim_value if d.HasField("dim_value")
            else d.dim_param
            for d in tensor.type.tensor_type.shape.dim
        ]

        print(f"  {tensor.name}: {dimensions}")

    print("\nOutputs:")

    for tensor in model.graph.output:

        dimensions = [
            d.dim_value if d.HasField("dim_value")
            else d.dim_param
            for d in tensor.type.tensor_type.shape.dim
        ]

        print(f"  {tensor.name}: {dimensions}")

    print("Graph nodes:", len(model.graph.node))

    print(
        f"File size: "
        f"{path.stat().st_size / 1024**2:.2f} MB"
    )


def export_model(name, source, size):

    destination = OUTPUT / (
        f"{name}_{size}.onnx"
    )

    print("\n" + "=" * 55)
    print("Model:", name)
    print("Resolution:", size)
    print("Source:", source)
    print("=" * 55)

    start = time.perf_counter()

    # Export using a temporary copy to preserve
    # the original trained checkpoint.

    with tempfile.TemporaryDirectory() as folder:

        temporary_weights = (
            Path(folder) / f"{name}.pt"
        )

        shutil.copy2(
            source,
            temporary_weights
        )

        model = YOLO(
            str(temporary_weights),
            task="detect"
        )

        exported = model.export(
            format="onnx",
            imgsz=size,
            batch=1,
            opset=OPSET,
            dynamic=False,
            simplify=True,
            half=False,
            nms=False,
            device="cpu"
        )

        exported = Path(exported)

        if not exported.exists():
            raise FileNotFoundError(exported)

        onnx.checker.check_model(
            onnx.load(str(exported))
        )

        shutil.copy2(
            exported,
            destination
        )

    elapsed = time.perf_counter() - start

    inspect_onnx(destination)

    print(f"\nExport time: {elapsed:.2f} seconds")
    print("Saved:", destination)

    return {
        "model": name,
        "source": str(source),
        "output": str(destination),
        "image_size": size,
        "opset": OPSET,
        "size_mb": round(
            destination.stat().st_size / 1024**2,
            2
        ),
        "export_seconds": round(elapsed, 2),
        "validation": "passed"
    }


def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    for path in MODELS.values():

        if not path.exists():
            raise FileNotFoundError(path)

    report = []
    failures = []

    print("\n========== ONNX EXPORT ==========")

    for name, path in MODELS.items():

        for size in SCALES:

            try:

                result = export_model(
                    name,
                    path,
                    size
                )

                report.append(result)

            except Exception as error:

                print(
                    f"Export failed: "
                    f"{name}_{size}"
                )

                print("Error:", error)

                failures.append({
                    "model": name,
                    "image_size": size,
                    "error": str(error)
                })

    report_path = OUTPUT / "export_report.json"

    report_path.write_text(
        json.dumps({
            "successful": report,
            "failed": failures
        }, indent=4)
    )

    print("\n========== EXPORT SUMMARY ==========")

    print("Successful exports:", len(report))
    print("Failed exports:", len(failures))

    for result in report:

        print(
            f"{result['model']}_"
            f"{result['image_size']}.onnx | "
            f"{result['size_mb']} MB | PASSED"
        )

    print("\nReport:", report_path)

    if failures:
        raise SystemExit(1)

    print("\nALL MODELS EXPORTED SUCCESSFULLY")


if __name__ == "__main__":
    main()
