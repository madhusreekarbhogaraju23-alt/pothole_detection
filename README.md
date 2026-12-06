# Pothole Detection and Edge AI Model Conversion

A computer vision prototype for detecting potholes in road images and prerecorded videos using YOLO detectors, multi-scale inference and bounding-box fusion. Individual detectors are exported to ONNX, RKNN and QNN.

## Quick start
```bash
conda activate pothole-ai
python scripts/combined_inference.py --device mps --models custom rdd mine --conf 0.25
python scripts/video_inference.py --device mps --stride 1 --conf 0.25
```
Place images in `inputs/images` and videos in `inputs/videos`. See `docs/09_execution_guide.md` for setup and verification.

## Documentation
- [01 — Project Overview](docs/01_project_overview.md)
- [02 — Dataset Preparation](docs/02_dataset_preparation.md)
- [03 — Model Training](docs/03_model_training.md)
- [04 — Inference Pipeline](docs/04_inference_pipeline.md)
- [05 — Onnx Conversion](docs/05_onnx_conversion.md)
- [06 — Rknn Conversion](docs/06_rknn_conversion.md)
- [07 — Qnn Conversion](docs/07_qnn_conversion.md)
- [08 — Results And Limitations](docs/08_results_and_limitations.md)
- [09 — Execution Guide](docs/09_execution_guide.md)

## Status
Image/video demonstration and model export completed. ONNX CPU execution tested; RKNN and QNN hardware inference and numerical equivalence not validated. QNN libraries are Linux x86-64, not Snapdragon deployment binaries. Webcam excluded from scope.
