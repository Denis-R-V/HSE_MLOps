"""Evaluate on the same labelled holdout as the PyTorch FP32 reference."""
import argparse
import numpy as np
from common import make_runner, compare, save_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',choices=['ov','trt','triton'],required=True)
    p.add_argument('--model',required=True,help='Path, or host:8001 for triton')
    p.add_argument('--batch',type=int,default=8); p.add_argument('--out',required=True)
    a=p.parse_args()
    if not 1 <= a.batch <= 32: p.error('Batch must be 1..32')
    x=np.load('artifacts/eval_images.npy',mmap_mode='r')
    y=np.load('artifacts/eval_labels.npy'); ref=np.load('artifacts/reference_logits.npy')
    run=make_runner(a.backend,a.model)
    actual=np.concatenate([run(x[i:i+a.batch].copy()) for i in range(0,len(x),a.batch)])
    report=compare(ref,actual,y); report.update(vars(a))
    save_json(a.out,report); np.save(a.out.removesuffix('.json')+'_logits.npy',actual)
    print(report)
if __name__ == '__main__': main()
