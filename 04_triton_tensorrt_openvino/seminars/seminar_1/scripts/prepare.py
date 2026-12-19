"""Build disjoint calibration/evaluation tensors and export ResNet18 ONNX."""
import argparse
import copy
import hashlib
import tarfile
import urllib.request
from pathlib import Path
import numpy as np
from common import save_json

WNIDS = {'n01440764':0, 'n02102040':217, 'n02979186':482, 'n03000684':491,
         'n03028079':497, 'n03394916':566, 'n03417042':569, 'n03425413':571,
         'n03445777':574, 'n03888257':701}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default='data/imagenette2-160')
    p.add_argument('--download', action='store_true')
    p.add_argument('--calib-per-class', type=int, default=30)
    p.add_argument('--eval-per-class', type=int, default=50)
    a = p.parse_args()
    if min(a.calib_per_class, a.eval_per_class) < 1: p.error('Counts must be positive')
    import torch
    from torchvision.models import resnet18, ResNet18_Weights
    from PIL import Image
    root = Path(a.root)
    if a.download and not root.exists():
        if root.name != 'imagenette2-160': p.error('Download expects root named imagenette2-160')
        root.parent.mkdir(parents=True, exist_ok=True)
        archive = root.parent / 'imagenette2-160.tgz'
        urllib.request.urlretrieve('https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz', archive)
        with tarfile.open(archive) as tar:
            tar.extractall(root.parent, filter='data')
    weights = ResNet18_Weights.IMAGENET1K_V1
    transform = weights.transforms()
    out = Path('artifacts'); out.mkdir(exist_ok=True)
    for split, count, name in [('train', a.calib_per_class, 'calib'), ('val', a.eval_per_class, 'eval')]:
        entries = []
        for wnid, target in WNIDS.items():
            files = sorted((root / split / wnid).glob('*.JPEG'))
            if len(files) < count: raise RuntimeError(f'Not enough images: {split}/{wnid}')
            # Fixed seeded selection, independent of filesystem enumeration order.
            ids = np.random.default_rng(42).choice(len(files), count, replace=False)
            entries.extend((files[i], target) for i in ids)
        arr = np.lib.format.open_memmap(out / f'{name}_images.npy', mode='w+',
                 dtype='float32', shape=(len(entries),3,224,224))
        manifest = []
        for i, (path, target) in enumerate(entries):
            with Image.open(path) as img: arr[i] = transform(img.convert('RGB')).numpy()
            manifest.append({'path': str(path), 'target':target,
                             'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        arr.flush(); del arr
        np.save(out / f'{name}_labels.npy', np.array([y for _, y in entries], dtype=np.int64))
        save_json(out / f'{name}_manifest.json', manifest)
    model = resnet18(weights=weights).eval()
    inputs = np.load(out / 'eval_images.npy', mmap_mode='r')
    logits = []
    with torch.inference_mode():
        for i in range(0, len(inputs), 8):
            logits.append(model(torch.from_numpy(inputs[i:i+8].copy())).numpy())
    np.save(out / 'reference_logits.npy', np.concatenate(logits))
    class FP16Body(torch.nn.Module):
        def __init__(self, source):
            super().__init__(); self.body = copy.deepcopy(source).half()
        def forward(self, images):
            return self.body(images.to(torch.float16)).to(torch.float32)
    for filename, exported in [('resnet18.onnx', model), ('resnet18_fp16.onnx', FP16Body(model).eval())]:
        torch.onnx.export(exported, (torch.randn(2,3,224,224),), str(out / filename),
            input_names=['images'], output_names=['logits'], dynamo=True,
            dynamic_shapes=({0:torch.export.Dim('batch', min=1,max=32)},),
            opset_version=18, external_data=False)
        import onnx
        onnx.checker.check_model(str(out / filename))
    save_json(out / 'contract.json', {'input':'images', 'input_shape':['N',3,224,224],
       'output':'logits', 'output_shape':['N',1000], 'dtype':'float32',
       'weights':'ResNet18_Weights.IMAGENET1K_V1', 'classes':weights.meta['categories'],
       'transform':str(transform), 'seed':42, 'batch_range':[1,32]})
    print('Prepared artifacts; evaluation images:', len(inputs))
if __name__ == '__main__': main()
