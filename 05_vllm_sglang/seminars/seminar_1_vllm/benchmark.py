"""Run one closed-loop experiment and save every request, including failures."""
import argparse, asyncio, hashlib, json, math, platform, sys
from pathlib import Path
from datetime import datetime, timezone
import importlib.metadata
import httpx, os
from client import run

def percentile(values, q):
    x = sorted(v for v in values if v is not None)
    if not x: return None
    return x[max(0,math.ceil(q*len(x))-1)]

def summarize(rows, wall, first_slo, e2e_slo):
    ok = [r for r in rows if r['ok']]
    good = [r for r in ok if r['finish_reason']=='stop' and r['first_text_s'] is not None
            and r['first_text_s']<=first_slo and r['e2e_s']<=e2e_slo]
    has_usage = all(isinstance(r['completion_tokens'],int) for r in ok)
    return dict(requests=len(rows), successful=len(ok), errors=len(rows)-len(ok),
        stop=sum(r['finish_reason']=='stop' for r in ok),
        length=sum(r['finish_reason']=='length' for r in ok), wall_s=wall,
        successful_rps=len(ok)/wall,
        output_tokens_per_s=sum(r['completion_tokens'] for r in ok)/wall if ok and has_usage else None,
        usage_coverage=len([r for r in ok if r['completion_tokens'] is not None])/len(ok) if ok else 0,
        first_text_p50_s=percentile([r['first_text_s'] for r in ok],.5),
        first_text_p95_s=percentile([r['first_text_s'] for r in ok],.95),
        e2e_p95_s=percentile([r['e2e_s'] for r in ok],.95),
        tpot_proxy_p50_s=percentile([r['tpot_proxy_s'] for r in ok],.5),
        transport_slo_pass_rate=len(good)/len(rows), transport_slo_rps=len(good)/wall,
        first_text_slo_s=first_slo, e2e_slo_s=e2e_slo)

async def execute(a):
    path=Path(a.data); raw=path.read_bytes()
    items=[json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    if a.limit: items=items[:a.limit]
    schema=json.loads(Path(a.schema).read_text()) if a.schema else None
    out=Path(a.out)
    if out.exists(): raise FileExistsError(f'{out} already exists; choose a new run name')
    out.mkdir(parents=True)
    # Warmup is deliberate and separate. For cache studies use the prescribed warm file.
    if a.warm:
        warm=[json.loads(s) for s in Path(a.warm).read_text().splitlines() if s.strip()]
        wr,ww=await run(warm,a.base,a.model,1,a.cap,schema)
        (out/'warmup.json').write_text(json.dumps(dict(rows=wr,wall_s=ww),ensure_ascii=False,indent=2))
        if not all(r['ok'] for r in wr): raise RuntimeError('Warmup failed; inspect warmup.json')
    async def snapshot(name):
        if not a.metrics_url: return
        headers={'Authorization':'Bearer '+os.environ['API_KEY']} if os.getenv('API_KEY') else {}
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=10,headers=headers) as c:
                r=await c.get(a.metrics_url);r.raise_for_status()
                (out/name).write_text(r.text)
        except Exception as e:
            (out/(name+'.error.txt')).write_text(type(e).__name()+': '+str(e))
    await snapshot('metrics_before.txt')
    rows,wall=await run(items,a.base,a.model,a.concurrency,a.cap,schema)
    await snapshot('metrics_after.txt')
    summary=summarize(rows,wall,a.first_slo,a.e2e_slo)
    result=dict(config=vars(a),timestamp=datetime.now(timezone.utc).isoformat(),
        data_sha256=hashlib.sha256(raw).hexdigest(),python=sys.version,
        platform=platform.platform(),httpx=importlib.metadata.version('httpx'),
        summary=summary,rows=rows)
    (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if summary['errors']: print('There are failed requests; keep them in the report.',file=sys.stderr)

def parser():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    p.add_argument('--base',default='http://127.0.0.1:8000/v1')
    p.add_argument('--model',default='qwen-lab');p.add_argument('--concurrency',type=int,default=1)
    p.add_argument('--cap',type=int,default=128);p.add_argument('--limit',type=int)
    p.add_argument('--metrics-url')
    p.add_argument('--warm');p.add_argument('--schema')
    p.add_argument('--first-slo',type=float,default=2);p.add_argument('--e2e-slo',type=float,default=15)
    return p
if __name__=='__main__': asyncio.run(execute(parser().parse_args()))
