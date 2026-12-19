"""Shared runners. Imports of accelerators are deliberately lazy."""
import json
from pathlib import Path
import numpy as np

def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')

def compare(ref, actual, labels):
    if actual.shape != ref.shape or not np.isfinite(actual).all():
        raise ValueError('Invalid output shape or nonfinite logits')
    ref_top = ref.argmax(1); top = actual.argmax(1)
    return dict(samples=len(labels), accuracy=float((top == labels).mean()),
                reference_accuracy=float((ref_top == labels).mean()),
                accuracy_drop_pp=float(((ref_top == labels).mean()-(top == labels).mean())*100),
                agreement=float((top == ref_top).mean()),
                max_abs_error=float(np.max(np.abs(actual-ref))),
                mean_abs_error=float(np.mean(np.abs(actual-ref))))

def make_runner(backend, model, hint='LATENCY'):
    if backend == 'ov':
        import openvino as ov
        core = ov.Core()
        compiled = core.compile_model(model, 'CPU', {
            'PERFORMANCE_HINT': hint, 'INFERENCE_PRECISION_HINT': ov.Type.f32})
        request = compiled.create_infer_request()
        def run(x):
            request.infer({'images': x})
            return request.get_output_tensor(0).data.copy()
        return run
    if backend == 'trt':
        import torch
        import tensorrt as trt
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(Path(model).read_bytes())
        if engine is None: raise RuntimeError('Cannot deserialize engine on this GPU/runtime')
        for name in ('images', 'logits'):
            if engine.get_tensor_dtype(name) != trt.float32:
                raise ValueError('This runner requires FP32 input and output')
        context = engine.create_execution_context()
        stream = torch.cuda.Stream()
        buffers = {}
        def run(x):
            # Keep runtime/engine alive; a single context is used sequentially.
            _ = runtime, engine, logger
            x = np.ascontiguousarray(x, dtype=np.float32)
            with torch.cuda.stream(stream):
                if not context.set_input_shape('images', x.shape):
                    raise ValueError('Input shape is outside engine profile')
                shape = tuple(context.get_tensor_shape('logits'))
                if any(d < 0 for d in shape): raise ValueError('Unresolved output shape')
                if x.shape not in buffers:
                    buffers[x.shape] = (torch.empty(x.shape, device='cuda'),
                                        torch.empty(shape, device='cuda'))
                dx, dy = buffers[x.shape]
                dx.copy_(torch.from_numpy(x))
                context.set_tensor_address('images', dx.data_ptr())
                context.set_tensor_address('logits', dy.data_ptr())
                if not context.execute_async_v3(stream.cuda_stream):
                    raise RuntimeError('TensorRT execution failed')
                out = dy.cpu()
            stream.synchronize()
            return out.numpy().copy()
        return run
    if backend == 'triton':
        import tritonclient.grpc as grpc
        client = grpc.InferenceServerClient(url=model)
        if not client.is_model_ready('resnet18', '1'): raise RuntimeError('Model is not ready')
        def run(x):
            inp = grpc.InferInput('images', x.shape, 'FP32')
            inp.set_data_from_numpy(np.ascontiguousarray(x))
            return client.infer('resnet18', [inp], model_version='1',
                                outputs=[grpc.InferRequestedOutput('logits')],
                                client_timeout=10).as_numpy('logits')
        return run
    raise ValueError(backend)
