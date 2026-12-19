"""Streaming client: text fragments are not tokens."""
import asyncio, json, time, os
import httpx

async def events(response):
    data = []
    async for line in response.aiter_lines():
        if not line:
            if data:
                yield '\n'.join(data)
                data = []
        elif line.startswith('data:'):
            data.append(line[5:].lstrip())
    if data:
        yield '\n'.join(data)

async def request(client, base, model, item, cap=128, schema=None):
    start = time.perf_counter()
    row = dict(id=item['id'], group=item.get('group', 'all'), ok=False,
               first_text_s=None, last_text_s=None, text='', fragments=0,
               finish_reason=None, prompt_tokens=None, completion_tokens=None,
               error=None, expected=item.get('expected'))
    body = dict(model=model, messages=item['messages'], temperature=0,
                top_p=1, max_tokens=cap, stream=True,
                stream_options={'include_usage': True})
    if schema:
        body['response_format'] = {'type':'json_schema', 'json_schema':{
            'name':'ticket', 'schema':schema}}
    done = False
    try:
        # Total request deadline, including a peer that sends data forever.
        async with asyncio.timeout(120):
            async with client.stream('POST', base.rstrip('/')+'/chat/completions', json=body) as r:
                r.raise_for_status()
                async for raw in events(r):
                    if raw == '[DONE]':
                        done = True
                        break
                    msg = json.loads(raw)
                    if msg.get('error'):
                        raise RuntimeError(str(msg['error']))
                    usage = msg.get('usage') or {}
                    for k in ('prompt_tokens','completion_tokens'):
                        if k in usage:
                            row[k] = usage[k]
                    for c in msg.get('choices', []):
                        if c.get('index', 0) != 0:
                            continue
                        fragment = (c.get('delta') or {}).get('content')
                        if fragment:
                            elapsed = time.perf_counter()-start
                            if row['first_text_s'] is None:
                                row['first_text_s'] = elapsed
                            row['last_text_s'] = elapsed
                            row['text'] += fragment
                            row['fragments'] += 1
                        if c.get('finish_reason'):
                            row['finish_reason'] = c['finish_reason']
        if not done or row['finish_reason'] is None:
            raise RuntimeError('Stream ended without DONE or finish_reason')
        row['ok'] = True
    except Exception as exc:
        row['error'] = type(exc).__name__+': '+str(exc)
    row['e2e_s'] = time.perf_counter()-start
    n = row['completion_tokens']
    row['tpot_proxy_s'] = ((row['last_text_s']-row['first_text_s'])/(n-1)
        if row['ok'] and n and n>1 and row['fragments']>1 else None)
    return row

async def run(items, base, model, concurrency=1, cap=128, schema=None):
    if concurrency < 1 or cap < 1 or not items:
        raise ValueError('Need nonempty data, concurrency>=1, cap>=1')
    rows = [None]*len(items)
    queue = asyncio.Queue()
    for i,item in enumerate(items):
        queue.put_nowait((i,item))
    headers = {'Authorization': 'Bearer '+os.environ['API_KEY']} if os.getenv('API_KEY') else {}
    async with httpx.AsyncClient(trust_env=False, timeout=120, headers=headers,
        limits=httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)) as client:
        async def worker():
            while True:
                try:
                    i,item = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                rows[i] = await request(client, base, model, item, cap, schema)
        start = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(min(concurrency,len(items)))))
        wall = time.perf_counter()-start
    return rows, wall
