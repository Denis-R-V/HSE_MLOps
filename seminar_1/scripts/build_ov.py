"""Convert FP32 ONNX to OpenVINO IR and optionally calibrate INT8."""
import argparse
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--int8',action='store_true'); a=p.parse_args()
    import openvino as ov
    core=ov.Core(); model=core.read_model('artifacts/resnet18.onnx')
    ov.save_model(model,'artifacts/resnet18.xml',compress_to_fp16=False)
    if a.int8:
        import nncf
        x=np.load('artifacts/calib_images.npy',mmap_mode='r')
        dataset=nncf.Dataset(range(len(x)),lambda i:{'images':x[i:i+1].copy()})
        quantized=nncf.quantize(model,dataset,subset_size=len(x))
        ov.save_model(quantized,'artifacts/resnet18_int8.xml',compress_to_fp16=False)
    print('IR written. Keep each XML together with its BIN file.')
if __name__ == '__main__': main()
