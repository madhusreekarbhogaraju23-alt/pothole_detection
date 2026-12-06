from pathlib import Path
import hashlib
root=Path.cwd()
if not (root/'scripts/combined_inference.py').is_file():
    raise SystemExit('Run from the pothole-detection project root.')
docs={}
docs['README.md']='''# Pothole Detection and Edge AI Model Conversion

A computer vision prototype for detecting potholes in road images and prerecorded videos using YOLO detectors, multi-scale inference and bounding-box fusion. Individual detectors are exported to ONNX, RKNN and QNN.

## Quick start
```bash
conda activate pothole-ai
python scripts/combined_inference.py --device mps --models custom rdd mine --conf 0.25
python scripts/video_inference.py --device mps --stride 1 --conf 0.25
```
Place images in `inputs/images` and videos in `inputs/videos`. See `docs/09_execution_guide.md` for setup and verification.

## Documentation
'''+ '\n'.join(f'- [{i:02d} — {name.replace("_"," ").title()}](docs/{i:02d}_{name}.md)' for i,name in enumerate(['project_overview','dataset_preparation','model_training','inference_pipeline','onnx_conversion','rknn_conversion','qnn_conversion','results_and_limitations','execution_guide'],1))+'''

## Status
Image/video demonstration and model export completed. ONNX CPU execution tested; RKNN and QNN hardware inference and numerical equivalence not validated. QNN libraries are Linux x86-64, not Snapdragon deployment binaries. Webcam excluded from scope.
'''
docs['docs/01_project_overview.md']='''# Project overview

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
'''
docs['docs/02_dataset_preparation.md']='''# Dataset preparation

## BharatPotHole
Source export: Roboflow workspace `yolo-ewrwa`, project `dashcam-mg6en`, version 14. Export metadata indicates CC BY 4.0; verify original attribution and redistribution terms before publication. Raw data retained at `datasets/raw/BharatPotHole/BharatPotHole`.

| Split | Original images | Clean images | Clean boxes |
|---|---:|---:|---:|
| Train | 5067 | 4891 | 9340 |
| Validation | 1345 | 1397 | 1134 |
| Test | 662 | 699 | 1065 |
| Total | 7074 | 6987 | 11539 |

## Processing
1. Validate image/label pairing and normalized YOLO coordinates.
2. Convert 371 polygon annotations to enclosing axis-aligned boxes; 11850 existing boxes retained at this stage, yielding 12221 boxes before deduplication.
3. Identify recording groups from filenames; 111 groups originally crossed splits.
4. Remove 86 duplicate copies using SHA-256; resolve eight minor annotation conflicts using tolerance 0.001 and quarantine one unique image with contradictory annotations.
5. Rebuild splits by recording group; validate the resulting dataset.

Final audit: 6987 unique image hashes, 161 recording groups, zero identified cross-split group overlaps, zero structural errors, 4110 annotated images and 2877 empty-label images. Manual review of 45 samples passed. Near-duplicates across different recordings and annotation completeness were not exhaustively verified.

Clean YAML: `datasets/processed/BharatPotHole_clean/data.yaml`.

Relevant scripts: `validate_dataset.py`, `inspect_annotations.py`, `convert_annotations.py`, `check_data_leakage.py`, `inspect_conflicts.py`, `rebuild_dataset.py`, `final_validation.py`, `visualize_annotations.py` (under `scripts/`). Review their current arguments before rerunning; raw data should remain unchanged.

## Separate Indian roads dataset
`datasets/pothole_india/data.yaml` was used for the YOLOv8s runs. Its source, split counts, license and leakage audit are not established by the available logs. Do not attribute BharatPotHole audit results to this dataset.
'''
docs['docs/03_model_training.md']='''# Model training

All three runs used pretrained YOLO weights, MPS, batch 8, image size 640, automatic optimizer and validation enabled.

| Run | Model | Dataset | Planned / recorded epochs | Patience | Seed | AMP | Workers |
|---|---|---|---|---:|---:|---|---:|
| outputs/training/yolov8n_pothole_v1 | YOLOv8n | BharatPotHole_clean | 50 / 45 | 15 | 42 | false | 0 |
| runs/detect/train | YOLOv8s | pothole_india | 3 / 3 | 100 | 0 | true | 8 |
| runs/pothole | YOLOv8s | pothole_india | 100 / 100 | 20 | 0 | true | 8 |

Best recorded epoch by validation mAP50–95:

| Run | Epoch | Precision | Recall | mAP50 | mAP50–95 | Final elapsed seconds |
|---|---:|---:|---:|---:|---:|---:|
| v8n | 30 | .32548 | .20723 | .19496 | .06251 | 11000.5 |
| v8s trial | 3 | .00493 | .60891 | .01875 | .00755 | 1090.02 |
| v8s final | 92 | .44859 | .35149 | .36380 | .18556 | 36880.6 |

Final epoch mAP50 / mAP50–95: v8n .13881 / .04732; trial .01875 / .00755; v8s final .35813 / .18104. The v8n stopped after 45 epochs, consistent with its patience setting. Different datasets prevent a controlled comparison. These are validation metrics, not independent test or ensemble metrics.

Full configurations and epoch histories are in each run's `args.yaml` and `results.csv`. The best mAP50–95 row is not necessarily the exact checkpoint selected by the trainer's fitness function.

## Checkpoints
Inference uses `models/final/pothole.pt`, `models/final/rdd.pt` and `runs/pothole/weights/best.pt`. The RDD model is external; original provenance and license require verification. A separate `models/final/pothole_v8s.pt` exists; see local checksum check below.
'''
docs['docs/04_inference_pipeline.md']='''# Inference pipeline

Final implementation: `scripts/combined_inference.py`; backup: `backups/combined_inference_final.py`. Video wrapper: `scripts/video_inference.py`.

Models: custom (`models/final/pothole.pt`, pothole class 0), RDD (`models/final/rdd.pt`, pothole class 3), mine (`runs/pothole/weights/best.pt`). Class selection uses pothole-related names. Inference passes use 640 and 960 resolutions, original and horizontally flipped frames. Candidate confidence 0.10, retained confidence 0.25, normalized area bounds 0.00005–0.60, fusion IoU 0.45, NMS IoU 0.40. Flipped coordinates are mapped back to original orientation. Overlapping boxes are grouped and coordinates averaged using confidence weights; cluster score is the maximum member confidence, not a calibrated probability. NMS removes remaining duplicates.

Earlier experiments included adaptive thresholds, slicing, multiscale and alternative fusion. A prior averaging scheme diluted confidence when detections were absent in other passes; the final approach avoids that denominator. No controlled ablation study was completed.

```bash
python scripts/combined_inference.py --device mps --models custom rdd mine --conf 0.25
python scripts/video_inference.py --device mps --stride 1 --conf 0.25
```
Image outputs: `outputs/final/improved_fusion` (eight images). Video outputs: `outputs/final/video_detection` (annotated MP4 and frame metrics CSV); earlier version retained in `video_detection_backup`. The original clip was 1005 frames at 25 FPS (40.2 s); an earlier stride-10 output had 101 frames at 2.5 FPS. Final output FPS has not been independently confirmed. Stride 1 is the recommended demonstration command, not a measured real-time claim.
'''
docs['docs/05_onnx_conversion.md']='''# ONNX conversion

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
'''
docs['docs/06_rknn_conversion.md']='''# RKNN conversion

Target selected for reference: Rockchip RK3588. Toolkit2 2.3.2 in Ubuntu 22.04 amd64 Docker on Apple Silicon.

```bash
# From project root on Mac, for a new container only
docker run --platform linux/amd64 -it --name pothole-rknn -v "$PWD:/workspace" -w /workspace ubuntu:22.04 bash
# Inside container
apt-get update
apt-get install -y python3 python3-pip python3-venv libgl1 libglib2.0-0 libgomp1
python3 -m venv /opt/rknn-env
source /opt/rknn-env/bin/activate
pip install --upgrade pip
pip install 'setuptools<81' 'rknn-toolkit2==2.3.2' 'onnx==1.18.0' 'numpy<2' 'protobuf<7'
python scripts/export_rknn.py
ls -lh models/rknn
```
For an existing stopped container use `docker start -ai pothole-rknn` and activate the environment instead of recreating it.

Conversion uses mean [0,0,0], standard deviation [255,255,255], target rk3588 and `do_quantization=False`. Build logs indicated FP16 weights. Both exports succeeded: `custom_640_rk3588.rknn` (~7.8 MiB) and `rdd_640_rk3588.rknn` (~23.44 MiB). No physical NPU runtime test, INT8 calibration or output equivalence test was performed. Host preprocessing and output decoding must be implemented and validated for the target runtime.
'''
docs['docs/07_qnn_conversion.md']='''# QNN conversion

Qualcomm QAIRT SDK 2.53.0.261127; Linux x86-64 model library target chosen because a specific Snapdragon chipset was not provided. Obtain the SDK from Qualcomm under its applicable license; do not redistribute it with the project.

```bash
# Mac, from project root; SDK already extracted under Downloads/qairt
mkdir -p tools/qnn models/qnn
cp -R ~/Downloads/qairt tools/qnn/
docker start -ai pothole-rknn
# Inside Docker
apt-get update
apt-get install -y clang build-essential libstdc++6 libglib2.0-0 libgomp1 libc++1 libc++abi1 file
python3 -m venv /opt/qnn-env
source /opt/qnn-env/bin/activate
export QNN_SDK_ROOT=/workspace/tools/qnn/qairt/2.53.0.261127
export PATH="$QNN_SDK_ROOT/bin/x86_64-linux-clang:$PATH"
export LD_LIBRARY_PATH="$QNN_SDK_ROOT/lib/x86_64-linux-clang:$LD_LIBRARY_PATH"
export PYTHONPATH="$QNN_SDK_ROOT/lib/python:$PYTHONPATH"
pip install numpy==1.26.4 onnx==1.16.2 onnxruntime scipy packaging pyyaml pandas==2.2.3
qnn-onnx-converter --help
qnn-model-lib-generator --help
for model in custom_640 rdd_640; do
  qnn-onnx-converter --input_network "models/onnx/$model.onnx" --output_path "models/qnn/$model.cpp" || break
done
for model in custom_640 rdd_640; do
  qnn-model-lib-generator -c "models/qnn/$model.cpp" -b "models/qnn/$model.bin" -t x86_64-linux-clang -o "models/qnn/$model" || break
done
find models/qnn -name '*.so' -exec ls -lh {} \\;
```
The dependency commands reflect known setup steps, not a fully verified clean-install lockfile. Capture `pip freeze` inside the working QNN environment for exact reproducibility.

Outputs per detector: `.cpp` graph, `.bin` weights/constants, `_net.json` graph metadata and compiled `.so` under the model's `x86_64-linux-clang` directory. Custom: ~13 MiB library; RDD: ~43 MiB library. FP32 conversion without INT8 quantization. Missing libc++ and pandas were resolved; missing onnxsim produced a nonfatal warning. Clang C99 initializer warnings did not prevent library generation. The missing `file` utility was a verification-tool issue, not a model failure.

These libraries are not standalone executables or Snapdragon HTP context binaries. Runtime execution, tensor layout checks, output decoding and numerical parity remain pending.
'''
docs['docs/08_results_and_limitations.md']='''# Results and limitations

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
'''
docs['docs/09_execution_guide.md']='''# Execution guide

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
'''
a=root/'models/final/pothole_v8s.pt'; b=root/'runs/pothole/weights/best.pt'
if a.is_file() and b.is_file():
    def sha(p):
        h=hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
        return h.hexdigest()
    same=sha(a)==sha(b)
    docs['docs/03_model_training.md']+=f'\nLocal SHA-256 comparison: the two v8s files are {"byte-identical" if same else "not byte-identical"}. The inference path remains unchanged.\n'
else: docs['docs/03_model_training.md']+='\nChecksum comparison unavailable: one or both files missing.\n'
for name,body in docs.items():
    p=root/name; p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists() and p.stat().st_size:
        print('SKIPPED nonempty:',name); continue
    p.write_text(body,encoding='utf-8'); print('CREATED:',name)
print('Finished. Existing nonempty documentation was preserved.')
