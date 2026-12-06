"""Run from ~/pothole-detection:  python prepare_and_train.py [--train]"""
import os, sys, shutil, yaml
from pathlib import Path

SRC = Path("datasets/raw/RDD2022_India/data").resolve()
OUT = Path("datasets/pothole_india").resolve()

names = yaml.safe_load((SRC / "data.yaml").read_text())["names"]
names = dict(enumerate(names)) if isinstance(names, list) else names
ids = [int(k) for k, v in names.items() if "pothole" in str(v).lower() or str(v).upper() == "D40"]
print("classes:", names, "-> pothole ids:", ids)
assert len(ids) == 1, "Could not identify the pothole class; check data.yaml"

shutil.rmtree(OUT, ignore_errors=True)  # only removes the generated copy
for split in ("train", "valid", "test"):
    n = pos = boxes = 0
    (OUT / "images" / split).mkdir(parents=True)
    (OUT / "labels" / split).mkdir(parents=True)
    for img in (SRC / "images" / split).rglob("*.jpg"):
        lab = SRC / "labels" / split / img.relative_to(SRC / "images" / split).with_suffix(".txt")
        rows = [l.split() for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
        keep = [" ".join(["0"] + r[1:]) for r in rows if int(float(r[0])) == ids[0]]
        os.symlink(img, OUT / "images" / split / img.name)
        (OUT / "labels" / split / (img.stem + ".txt")).write_text("\n".join(keep))
        n += 1; pos += bool(keep); boxes += len(keep)
    print(f"{split}: {n} images, {pos} with potholes, {boxes} boxes")

cfg = OUT / "data.yaml"
cfg.write_text(yaml.safe_dump({"path": str(OUT), "train": "images/train",
               "val": "images/valid", "test": "images/test", "names": {0: "pothole"}}))

if "--train" in sys.argv:
    import torch
    from ultralytics import YOLO
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    YOLO("yolov8s.pt").train(data=str(cfg), epochs=100, patience=20, imgsz=640,
                             batch=8, device=device, project=str(Path("runs").resolve()), name="pothole")
