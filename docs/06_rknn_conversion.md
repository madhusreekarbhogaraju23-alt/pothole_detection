# RKNN conversion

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
