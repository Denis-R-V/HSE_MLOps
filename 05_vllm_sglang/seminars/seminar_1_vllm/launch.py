"""Launch in the appropriate server virtualenv, not in the notebook environment."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('engine',choices=['vllm','sglang']);p.add_argument('--cache',choices=['on','off'],default='off')
p.add_argument('--budget',type=int,default=2048);p.add_argument('--seqs',type=int,default=16)
p.add_argument('--out',required=True);a=p.parse_args()
m=json.loads(Path('model.json').read_text());assert Path(m['path']).is_dir(), 'Run prepare_model.py on this server first'
prefix=[sys.executable,'-m','vllm.entrypoints.cli.main','serve'] if a.engine=='vllm' else [sys.executable,'-m','sglang.launch_server']
help_args=['--help=all'] if a.engine=='vllm' else ['--help']
h=subprocess.run(prefix+help_args,capture_output=True,text=True,check=True).stdout
if a.engine=='vllm':
    disable=next((x for x in ['--disable-prefix-caching','--no-enable-prefix-caching'] if x in h),None)
    if a.cache=='off' and not disable: raise RuntimeError('Installed vLLM has no recognized cache-disable flag')
    args=[m['path'],'--host','127.0.0.1','--port','8000','--served-model-name','qwen-lab',
          '--dtype','float16','--max-model-len','4096','--gpu-memory-utilization','0.85',
          '--max-num-seqs',str(a.seqs),'--max-num-batched-tokens',str(a.budget),
          '--enable-chunked-prefill','--generation-config','vllm',
          '--enable-prefix-caching' if a.cache=='on' else disable]
else:
    args=['--model-path',m['path'],'--host','127.0.0.1','--port','30000','--served-model-name','qwen-lab',
          '--dtype','float16','--context-length','4096','--mem-fraction-static','0.85',
          '--max-running-requests',str(a.seqs),'--chunked-prefill-size',str(a.budget),
          '--schedule-policy','fcfs','--enable-metrics']
    if a.cache=='off': args+=['--disable-radix-cache']
    for flag in args:
        if flag.startswith('--') and flag not in h: raise RuntimeError('Flag unsupported by installed SGLang: '+flag)
out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
(out/'command.json').write_text(json.dumps(prefix+args,indent=2))
(out/'model.json').write_text(json.dumps(m,indent=2))
(out/'help.txt').write_text(h)
(out/'pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
try: gpu=subprocess.check_output(['nvidia-smi'],text=True)
except (OSError,subprocess.CalledProcessError) as e: gpu=str(e)
(out/'gpu.txt').write_text(gpu)
print('Server logs:',out/'server.log',flush=True)
with (out/'server.log').open('w') as log:
    proc=subprocess.Popen(prefix+args,stdout=log,stderr=subprocess.STDOUT)
    try: code=proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        try: code=proc.wait(timeout=30)
        except subprocess.TimeoutExpired: proc.kill();code=proc.wait()
sys.exit(code)
