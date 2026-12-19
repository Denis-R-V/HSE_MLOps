"""Build a strongly typed TensorRT 11 engine on the serving GPU."""
import argparse
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--onnx', required=True); p.add_argument('--out', required=True)
    a=p.parse_args()
    import tensorrt as trt
    if int(trt.__version__.split('.')[0]) != 11:
        raise RuntimeError('Exercise targets TensorRT 11; use the supplied container')
    logger=trt.Logger(trt.Logger.WARNING)
    builder=trt.Builder(logger); network=builder.create_network()
    parser=trt.OnnxParser(network,logger)
    if not parser.parse_from_file(a.onnx):
        raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config=builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,1 << 30)
    profile=builder.create_optimization_profile()
    profile.set_shape("images", (1, 3, 224, 224), (8, 3, 224, 224), (32, 3, 224, 224))
    if not profile:
        raise RuntimeError("Profile rejected")
    config.add_optimization_profile(profile)
    blob=builder.build_serialized_network(network,config)
    if blob is None: raise RuntimeError('Engine build failed; inspect parser/build log')
    path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(bytes(blob))
    print(path)
if __name__ == '__main__': main()
