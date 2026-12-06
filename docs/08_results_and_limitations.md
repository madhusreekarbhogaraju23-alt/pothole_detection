# Results and limitations

## Deliverables
| Artifact | Count | Status |
|---|---:|---|
| PyTorch inference checkpoints | 3 | Used in prototype |
| ONNX models | 6 | Exported and CPU execution tested |
| RKNN models | 2 | Exported for RK3588 |
| QNN libraries | 2 | Compiled for Linux x86-64 |
| Final image examples | 8 | Output files present |
| Video demonstration | 1 | Annotated video and CSV present |

Approximate model sizes from Mac `ls -lh`: custom PT 6.2 MiB, RDD PT 85 MiB, separate v8s PT 21 MiB; custom ONNX 12 MiB each, mine and RDD ONNX 43 MiB each; RKNN 7.8 and 23 MiB; QNN libraries 13 and 43 MiB. Sizes are rounded, not a compression benchmark.

## Limitations
- Highest recorded validation mAP50 is 36.38%; mAP50–95 is 18.56%. No independent ensemble test metrics are available.
- Detectors are inconsistent on some dry/wet road images; false positives and missed potholes remain possible.
- Mine ONNX produced no detections on the demo set at threshold 0.25.
- Different training datasets prevent controlled comparison; Indian roads dataset provenance and leakage audit remain unverified.
- No physical RK3588 or Qualcomm accelerator testing, no INT8 calibration, no cross-runtime numerical parity, no real-time guarantee.
- Edge artifacts represent individual models, not the full fusion pipeline. QNN target is Linux x86-64; target-specific Snapdragon deployment remains future work.
- Final video FPS and external model/data/media redistribution rights require verification.

Prototype milestone is complete for planned conversion and offline demonstration; deployment validation is outside the completed scope.
