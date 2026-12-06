# Project overview

## Objective
Detect potholes in road imagery and prerecorded video, investigate complementary detectors and prepare individual models for edge runtime integration.

## Architecture
```mermaid
flowchart TD
 A[Image or video frame] --> B[Resize and horizontal flip passes]
 B --> C[Custom YOLO detector]
 B --> D[RDD detector]
 B --> E[Mine YOLOv8s detector]
 C --> F[Class and confidence filtering]
 D --> F
 E --> F
 F --> G[Box fusion and NMS]
 G --> H[Annotated image or video]
 C --> I[ONNX export]
 D --> I
 E --> I
 I --> J[ONNX Runtime CPU]
 I --> K[Selected 640 models: RKNN]
 I --> L[Selected 640 models: QNN]
```
The edge exports do not include the Python ensemble, preprocessing orchestration or final fusion logic.

## Technology stack
MacBook Pro M1 Pro, macOS ARM64, Python 3.11.18, conda, PyTorch 2.15.0, Ultralytics 8.4.226, OpenCV 5.1.0.95, NumPy, ONNX Runtime 1.32.0, Docker Linux amd64, RKNN Toolkit2 2.3.2 and Qualcomm QAIRT 2.53.0.261127.

## Scope
Offline image/video detection and conversion proof of concept. No webcam, field deployment, real-time guarantee or safety certification.
