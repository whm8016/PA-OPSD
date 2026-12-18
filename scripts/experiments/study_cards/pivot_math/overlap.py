"""Audit visibility before interpreting free generation."""
from .panel import *
from ...tutor_repair.task import split,H,q,date
from collections import Counter
from datetime import datetime
import re
def run(out):
    out.mkdir()
    p=BASE/'panel01'
    train,probe,dev=[rows(p/(k+'.jsonl')) for k in ('train','probe','dev')]
    normalize=lambda t:re.sub(r'[\s$]+','',t.split(']',1)[1].split('知识点:')[0].split('时间:')[0])
    def parts(x):
        t,h,_=split(x)
        assert all(datetime.fromisoformat(date(z))<datetime.fromisoformat(date(t)) for z in h[H])
        return t,h[H]
    cur,old=zip(*(parts(x) for x in train))
    past=sum(old,[])
    seen={q(t) for t in list(cur)+past}
    stems={normalize(t) for t in list(cur)+past}
    selected={x['id'] for x in rows(OLD/'dev.jsonl')}
    keys={x['id'] for x in probe}
    counts={}
    for x in dev:
        t,h=parts(x)
        rec=dict(id=x['id'],q=q(t),current=q(t) in seen,text=normalize(t) in stems,
                 shared=sorted({q(z) for z in h}&seen),review=x['id'] in selected,probe=x['id'] in keys)
        add(out/'overlap.jsonl',rec)
    for key in ['all','review','probe']:
        data=[x for x in rows(out/'overlap.jsonl') if key=='all' or x[key]]
        counts[key]=dict(n=len(data),current_seen=sum(x['current'] for x in data),stem_seen=sum(x['text'] for x in data),
                         histories_intersect=sum(bool(x['shared']) for x in data))
    print(counts)
    save(out/'verified.json',dict(code=sha(__file__),manifest=sha(p/'manifest.json'),counts=counts,
        sha=sha(out/'overlap.jsonl'),api=0))
if __name__=='__main__':run(BASE/sys.argv[1])
