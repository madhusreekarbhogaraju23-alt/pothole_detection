# Execution guide

## Host setup
```bash
cd ~/pothole-detection
conda create -n pothole-ai python=3.11
conda activate pothole-ai
pip install -r docs/requirements_final.txt
```
Skip environment creation/install if the working environment already exists. The requirements snapshot is host-specific; fresh installation on other platforms is not verified. RKNN and QNN use separate Docker environments, not the host environment.

## Demonstration
```bash
python scripts/combined_inference.py --device mps --models custom rdd mine --conf 0.25
python scripts/video_inference.py --device mps --stride 1 --conf 0.25
open outputs/final/improved_fusion
open outputs/final/video_detection
```
Use CPU instead of MPS on a supported non-Apple host if necessary. Keep the mine checkpoint at `runs/pothole/weights/best.pt` unless updating the script explicitly.

## Project layout
```
inputs/images, inputs/videos       Demo inputs
scripts/                         Dataset, training, inference, export code
models/final                     Checkpoints
models/onnx                      Portable model exports
models/rknn                      Rockchip exports
models/qnn                       Qualcomm graph and library artifacts
runs/pothole                     YOLOv8s training and mine checkpoint
outputs/training                 Baseline training logs
outputs/final                    Demonstrations and experiments
docs/                            Documentation and requirements
tools/qnn                        Local proprietary SDK (exclude from sharing)
```

## Packaging
Keep source, documentation, training CSV/YAML, selected demo outputs and authorized models. Exclude proprietary SDK, caches, `.DS_Store`, raw datasets and unlicensed media from public distribution. Preserve experimental scripts locally. Large model files may require separate release storage. Do not delete existing files to prepare a package. See conversion chapters for Docker commands.
