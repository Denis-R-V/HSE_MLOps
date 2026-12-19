"""Collect runs into CSV and plot observed latency versus throughput."""
import argparse,csv,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',nargs='?',default='results');a=p.parse_args()
rows=[]
for path in sorted(Path(a.root).glob('**/result.json')):
    r=json.loads(path.read_text());rows.append(dict(run=str(path.parent),concurrency=r['config']['concurrency'],**r['summary']))
if not rows: raise SystemExit('No result.json found')
with (Path(a.root)/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(8,5))
for r in rows:
    if r['first_text_p95_s'] is not None:
        ax.scatter(r['successful_rps'],r['first_text_p95_s']);ax.annotate(Path(r['run']).name,(r['successful_rps'],r['first_text_p95_s']),fontsize=7)
ax.set(xlabel='Successful requests / s',ylabel='p95 first text (s)');ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(Path(a.root)/'latency_throughput.png',dpi=160)
print('Saved summary.csv and latency_throughput.png')
