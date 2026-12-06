# QNN conversion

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
find models/qnn -name '*.so' -exec ls -lh {} \;
```
The dependency commands reflect known setup steps, not a fully verified clean-install lockfile. Capture `pip freeze` inside the working QNN environment for exact reproducibility.

Outputs per detector: `.cpp` graph, `.bin` weights/constants, `_net.json` graph metadata and compiled `.so` under the model's `x86_64-linux-clang` directory. Custom: ~13 MiB library; RDD: ~43 MiB library. FP32 conversion without INT8 quantization. Missing libc++ and pandas were resolved; missing onnxsim produced a nonfatal warning. Clang C99 initializer warnings did not prevent library generation. The missing `file` utility was a verification-tool issue, not a model failure.

These libraries are not standalone executables or Snapdragon HTP context binaries. Runtime execution, tensor layout checks, output decoding and numerical parity remain pending.
