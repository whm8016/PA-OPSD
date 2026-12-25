from pathlib import Path
import json,hashlib
B=Path("outputs/pa_opsd")
ROOT=B/'harness_forward140_20261223_r1'
HERE=Path(__file__).parent
LIVE=B/'live_harness_20261222_r1'
CTRL=LIVE/'train02_retain_formal/result'
BASELINE=B/'pi_trial22_20261222_r1/score02'
OLD=B/'harness_evidence_20261222_r1/build01'
NEW=B/'harness_rank_20261223_r1/final02'
PUBLIC=LIVE/'pool01/public.jsonl'
SRC=dict(retain=LIVE/'pack02/retain/dev.jsonl',old=OLD/'dev.jsonl',new=NEW/'dev.jsonl')
PIN='4744f362d2de46bc41dae450d621c3d867ea0acdbcf3e699c25b6bc7d01b1e08'
PORTS=[21592,21647]
def read(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):return list(map(json.loads,p.open(encoding='utf8')))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=1)
def save(p,x):
    with p.open('x',encoding='utf8') as f:
        for z in x:print(json.dumps(z,ensure_ascii=False),file=f)
def records(x):return json.loads(x['public'][1]['content'].split('学情记录\n')[1].splitlines()[0])['可引用历史']
