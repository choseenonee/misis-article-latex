# -*- coding: utf-8 -*-
"""Synthetic reranking latency benchmark. No music relevance ground truth."""
import argparse, csv, json, os, random, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

MODEL = 'lovedheart/Qwen3.5-9B-FP8'
SYSTEM = ('Rank music candidates for the requested context using only supplied metadata. '
          'Return a JSON array of exactly 5 distinct candidate IDs, best first. '
          'Do not return explanations or invent IDs.')
CONTEXTS = ['Quiet instrumental music for reading', 'Energetic music for running',
            'Relaxed acoustic music for an evening', 'Electronic music for focused work']

def make_case(n, repeat):
    rng = random.Random(10000 * n + repeat)
    tracks = []
    for i in range(n):
        tracks.append({'id': f'T{i:03}', 'genre': rng.choice(['jazz', 'rock', 'ambient', 'electronic', 'folk']),
                       'tempo_bpm': rng.randint(60, 180), 'energy': round(rng.random(), 2),
                       'vocal': rng.choice([True, False])})
    rng.shuffle(tracks)
    return {'context': CONTEXTS[repeat % len(CONTEXTS)], 'candidates': tracks}

def run_one(task, endpoint, key, structured=False):
    n, repeat, concurrency, phase = task
    case = make_case(n, repeat)
    payload = {'model': MODEL, 'messages': [{'role': 'system', 'content': SYSTEM},
               {'role': 'user', 'content': json.dumps(case, separators=(',', ':'))}],
               'temperature': 0, 'max_tokens': 128, 'stream': False,
               'chat_template_kwargs': {'enable_thinking': False}}
    if structured:
        payload['response_format'] = {'type': 'json_schema', 'json_schema': {
            'name': 'ranked_tracks', 'strict': True, 'schema': {
                'type': 'array', 'minItems': 5, 'maxItems': 5,
                'items': {'type': 'string', 'enum': sorted(t['id'] for t in case['candidates'])}}}}
    request = urllib.request.Request(endpoint.rstrip('/') + '/chat/completions',
        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json', 'Authorization': 'Bearer '+key})
    row = dict(phase=phase, candidates=n, concurrency=concurrency, repeat=repeat,
               utc=datetime.now(timezone.utc).isoformat(), valid=False, error='', output='',
               prompt_tokens='', completion_tokens='', finish_reason='', returned_model='')
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.load(response)
        choice = data['choices'][0]
        content = choice['message']['content'] or ''
        row.update(output=content, returned_model=data.get('model',''), finish_reason=choice.get('finish_reason',''),
                   prompt_tokens=data.get('usage',{}).get('prompt_tokens',''),
                   completion_tokens=data.get('usage',{}).get('completion_tokens',''))
        try:
            result=json.loads(content)
            allowed={x['id'] for x in case['candidates']}
            row['valid']=(isinstance(result,list) and len(result)==5 and
                          all(isinstance(x,str) for x in result) and len(set(result))==5 and set(result)<=allowed)
        except (ValueError, TypeError):
            row['valid']=False
    except Exception as exc:
        row['error']=type(exc).__name__
    row['seconds']=time.perf_counter()-start
    return row

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); p.add_argument('--repeats',type=int,default=20)
    p.add_argument('--structured', action='store_true', help='Constrain array length and allowed IDs with JSON Schema; validate uniqueness on client')
    a=p.parse_args()
    endpoint=os.environ['BENCH_ENDPOINT']; key=Path(os.environ['BENCH_KEY_FILE']).read_text(encoding='utf-8').strip()
    fields=['phase','candidates','concurrency','repeat','utc','seconds','valid','error','prompt_tokens','completion_tokens','finish_reason','returned_model','output','group_seconds']
    with open(a.out,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for n in [10,30,60]:
            row=run_one((n,-1,1,'warmup'),endpoint,key,a.structured);w.writerow(row);f.flush()
            print('warmup', n, round(row['seconds'],3), row['valid'],row['error'],flush=True)
        groups=[(n,c) for n in [10,30,60] for c in [1,4]]
        random.Random(20261103).shuffle(groups)
        for n,c in groups:
            tasks=[(n,r,c,'measure') for r in range(a.repeats)]
            start=time.perf_counter()
            with ThreadPoolExecutor(max_workers=c) as pool:
                rows=list(pool.map(lambda t:run_one(t,endpoint,key,a.structured),tasks))
            duration=time.perf_counter()-start
            for row in rows:row['group_seconds']=duration;w.writerow(row)
            f.flush()
            print('group',n,c,'requests',len(rows),'seconds',round(duration,3),'valid',sum(r['valid'] for r in rows),flush=True)
if __name__=='__main__':main()
