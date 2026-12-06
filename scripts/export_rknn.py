
from pathlib import Path
from rknn.api import RKNN
import time

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "models/onnx"
OUTPUT = ROOT / "models/rknn"

OUTPUT.mkdir(parents=True, exist_ok=True)

MODELS = [
    "custom_640",
    "rdd_640"
]

TARGET = "rk3588"


def check(ret, stage):
    if ret != 0:
        raise RuntimeError(
            f"{stage} failed: {ret}"
        )


def convert(name):

    source = INPUT / f"{name}.onnx"

    destination = OUTPUT / (
        f"{name}_{TARGET}.rknn"
    )

    if not source.exists():
        raise FileNotFoundError(source)

    start = time.perf_counter()

    rknn = RKNN(verbose=True)

    try:

        print("\n========== CONVERTING ==========")
        print("Model:", name)
        print("Target:", TARGET)

        check(
            rknn.config(
                mean_values=[[0, 0, 0]],
                std_values=[[255, 255, 255]],
                target_platform=TARGET
            ),
            "Configuration"
        )

        check(
            rknn.load_onnx(
                model=str(source)
            ),
            "ONNX loading"
        )

        check(
            rknn.build(
                do_quantization=False
            ),
            "Model building"
        )

        check(
            rknn.export_rknn(
                str(destination)
            ),
            "RKNN export"
        )

        if not destination.exists():
            raise FileNotFoundError(destination)

        print("\nCONVERSION SUCCESSFUL")
        print("Saved:", destination)

        print(
            f"Size: "
            f"{destination.stat().st_size / 1024**2:.2f} MiB"
        )

        print(
            f"Time: "
            f"{time.perf_counter() - start:.2f}s"
        )

    finally:
        rknn.release()


def main():

    failures = []

    for name in MODELS:

        try:
            convert(name)

        except Exception as error:

            print(f"FAILED: {name}")
            print(error)
            failures.append(name)

    print("\n========== SUMMARY ==========")
    print("Successful:", len(MODELS) - len(failures))
    print("Failed:", failures)

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
