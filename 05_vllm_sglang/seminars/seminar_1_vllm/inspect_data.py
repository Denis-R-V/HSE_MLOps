"""Run in the server environment: measure chat-template tokens before benchmarking."""
import argparse, json
from pathlib import Path
from transformers import AutoTokenizer
p=argparse.ArgumentParser();p.add_argument('data');p.add_argument('--cap',type=int,default=128);a=p.parse_args()
m=json.loads(Path('model.json').read_text())
t=AutoTokenizer.from_pretrained(m['path'],local_files_only=True)
rows=[json.loads(s) for s in Path(a.data).read_text().splitlines() if s.strip()]
tokens=[t.apply_chat_template(r['messages'],tokenize=True,add_generation_prompt=True) for r in rows]
lengths=[len(x) for x in tokens]
assert max(lengths)+a.cap<=4096, f'Context overflow: {max(lengths)}+{a.cap}>4096'
common=[]
for x,y in zip(tokens,tokens[1:]):
    n=0
    for u,v in zip(x,y):
        if u!=v: break
        n+=1
    common.append(n)
result=dict(data=a.data,model_revision=m['revision'],min_tokens=min(lengths),max_tokens=max(lengths),
            mean_tokens=sum(lengths)/len(lengths),lengths=lengths,adjacent_common_prefix=common)
Path(a.data+'.tokens.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
