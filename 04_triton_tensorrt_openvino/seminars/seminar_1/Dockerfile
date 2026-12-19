FROM nvcr.io/nvidia/tritonserver:26.09-py3
RUN python3 -m pip install --no-cache-dir torch torchvision onnx onnxscript numpy pillow 'tritonclient[grpc]'
WORKDIR /lab
