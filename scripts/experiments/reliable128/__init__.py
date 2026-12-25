"""Static, train-only reliability audit. No training, generation by Qwen, or official grading."""
import json, hashlib
from pathlib import Path
from ..grounded42 import (inputs, fixture, G, R as OLD, SRC as REF, PANEL, header, card, qid, rows, read, lines, dump, sha, hidden)
from ..tutor_harness20.design import ids, encode
SRC=Path(__file__).resolve().parent
R=OLD.parent/'reliable128_20261221_r1'
FIT=OLD.parent/'main24_20261221_r1/equal_fit02/payload/fit.jsonl'
PREV=OLD.parent/'tutor_demo_history20_20261220_r1/cross01/joint.jsonl'
MODEL='deepseek-v4-flash'
URL='https://myai.bupt.edu.cn/llm-gw/v1'
CAP=440
TASK_CAP=472

def cap_for(tag):
    assert tag in ('author','blind1','blind2','blind3','blind5')
    return TASK_CAP if tag in ('blind3','blind5') else CAP

DELIM='\n教师备课（不照抄）\n'

def digest(o):
    return hashlib.sha256(json.dumps(o,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def section(record):
    assert record['teacher'][0]==record['public'][0] and len(record['teacher'])==len(record['public'])==2
    pre,post=record['teacher'][1]['content'].split(DELIM)
    assert pre==record['public'][1]['content']
    return post

def freeze(d,name,value):
    p=d/name
    if not p.exists():
        (lines if p.suffix=='.jsonl' else dump)(p,value)
    assert (rows if p.suffix=='.jsonl' else read)(p)==value
    return sha(p)

def make_tea(item,note):
    return [item['public'][0],dict(item['public'][1],content=item['public'][1]['content']+DELIM+note)]

def cases():
    p=R/'source01'
    assert read(p/'manifest.json')['records']==sha(p/'cases.jsonl')
    ls=rows(p/'cases.jsonl')
    assert len(ls)==128 and [x['id'] for x in ls]==read(PANEL)['fit']
    return ls
