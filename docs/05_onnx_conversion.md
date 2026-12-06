# ONNX conversion

Export script: `scripts/export_onnx.py`. Three detectors at two fixed resolutions (640 and 960), batch 1, opset 12, FP32, simplify enabled, dynamic axes disabled, embedded NMS disabled. CPU export. Output: `models/onnx`.

```bash
python scripts/export_onnx.py
# zsh on macOS
for model in models/onnx/*.onnx; do
  yolo predict model="$model" source=inputs/images imgsz="${${model:t:r}##*_}" device=cpu conf=0.25 project="$PWD/outputs/onnx" name="${model:t:r}"
done
```
All six models executed on ONNX Runtime 1.32.0 CPUExecutionProvider. Reported average inference latency per image (excluding preprocessing and postprocessing):

| Model | 640 ms | 960 ms |
|---|---:|---:|
| custom | 30.2 | 64.5 |
| mine | 71.8 | 147.0 |
| rdd | 72.4 | 147.4 |

Mine produced zero detections on the eight demo images at confidence 0.25 in both exports; the cause was not investigated. Successful execution does not establish accuracy or numerical parity with PyTorch. Only custom and RDD at 640 were selected for edge conversion to limit scope and because mine showed no detections in this test.
