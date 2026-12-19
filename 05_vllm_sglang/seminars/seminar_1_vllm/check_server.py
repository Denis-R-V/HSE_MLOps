import argparse, httpx, json, os
p=argparse.ArgumentParser(); p.add_argument('--base',default='http://127.0.0.1:8000/v1');a=p.parse_args()
h={'Authorization':'Bearer '+os.environ['API_KEY']} if os.getenv('API_KEY') else {}
r=httpx.get(a.base.rstrip('/')+'/models',headers=h,timeout=10,trust_env=False);r.raise_for_status();print(json.dumps(r.json(),indent=2))
assert any(x['id']=='qwen-lab' for x in r.json()['data']), 'Expected served model qwen-lab'
