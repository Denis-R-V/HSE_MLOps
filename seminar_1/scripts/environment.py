"""Record package versions, platform and NVIDIA device information."""
import importlib.metadata
import platform
import subprocess
from common import save_json
versions={}
for name in ['torch','torchvision','onnx','onnxscript','numpy','openvino','nncf','tensorrt','tritonclient']:
    try: versions[name]=importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError: versions[name]=None
try:
    gpu=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=15).stdout
except (FileNotFoundError,subprocess.TimeoutExpired): gpu='not available'
save_json('results/environment.json',{'python':platform.python_version(),
    'platform':platform.platform(),'packages':versions,'nvidia_smi':gpu})
print('results/environment.json')
