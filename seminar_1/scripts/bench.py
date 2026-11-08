"""Host-tensor synchronous latency or OpenVINO asynchronous throughput."""
import argparse
import time
import numpy as np
from common import make_runner, save_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',choices=['ov','trt'],required=True)
    p.add_argument('--model',required=True); p.add_argument('--batch',type=int,default=1)
    p.add_argument('--seconds',type=float,default=15); p.add_argument('--async-ov',action='store_true')
    p.add_argument('--out',required=True); a=p.parse_args()
    if not 1<=a.batch<=32 or a.seconds<=0: p.error('Invalid batch or duration')
    x=np.load('artifacts/eval_images.npy',mmap_mode='r')[:a.batch].copy()
    if len(x)!=a.batch: p.error('Not enough evaluation samples')
    result=vars(a).copy()
    if a.async_ov:
        if a.backend!='ov': p.error('--async-ov requires --backend ov')
        import openvino as ov
        compiled=ov.Core().compile_model(a.model,'CPU',{
            'PERFORMANCE_HINT':'THROUGHPUT','INFERENCE_PRECISION_HINT':ov.Type.f32})
        queue=ov.AsyncInferQueue(compiled,jobs=0)
        for _ in range(20): queue.start_async({'images':x},share_inputs=False)
        queue.wait_all()
        count=0; start=time.perf_counter()
        while time.perf_counter()-start<a.seconds:
            queue.start_async({'images':x},share_inputs=False); count+=1
        queue.wait_all(); elapsed=time.perf_counter()-start
        result.update(mode='async throughput incl drain', requests=count,
            elapsed_s=elapsed, images_s=count*a.batch/elapsed,
            properties={k:str(compiled.get_property(k)) for k in
                ['NUM_STREAMS','INFERENCE_NUM_THREADS','OPTIMAL_NUMBER_OF_INFER_REQUESTS']})
    else:
        run=make_runner(a.backend,a.model)
        for _ in range(20): run(x)
        durations=[]; start=time.perf_counter()
        while time.perf_counter()-start<a.seconds:
            t=time.perf_counter(); run(x); durations.append((time.perf_counter()-t)*1000)
        elapsed=time.perf_counter()-start
        result.update(mode='sync host tensor to host logits',requests=len(durations),elapsed_s=elapsed,
             images_s=len(durations)*a.batch/elapsed,
             p50_ms=float(np.percentile(durations,50)),p95_ms=float(np.percentile(durations,95)))
    save_json(a.out,result); print(result)
if __name__ == '__main__': main()
