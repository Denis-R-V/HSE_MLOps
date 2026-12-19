"""Run before class in the server environment. Save an immutable model snapshot."""
import json, argparse
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
p=argparse.ArgumentParser();p.add_argument('--model',default='Qwen/Qwen2.5-3B-Instruct')
p.add_argument('--revision',default='main');a=p.parse_args()
sha=HfApi().model_info(a.model,revision=a.revision).sha
path=snapshot_download(a.model,revision=sha)
Path('model.json').write_text(json.dumps(dict(model=a.model,revision=sha,path=path),indent=2))
print('Saved model.json:',sha)
