"""Sensitivity to repeated items in the 86-person review."""
from pathlib import Path
from collections import Counter
import hashlib,json,sys
import numpy as np
p=Path('outputs/pa_opsd/tutor_spill_20261216_r1')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def load(f):return json.loads(f.read_text('utf8'))
def run(out):
    out.mkdir()
    f=p/'math03/records.jsonl'
    assert sha(f)==sha(p/'math02/records.jsonl')
    assert load(p/'confirm02/verified.json')['math']==sha(p/'math03/results.json')
    data=[json.loads(t) for t in f.read_text('utf8').splitlines()]
    x,y=([r for r in data if r['arm']==k] for k in ['cal','scale'])
    assert len(x)==len(y)==86 and [(t['j'],t['q']) for t in x]==[(t['j'],t['q']) for t in y]
    counts=Counter(z['q'] for z in x)
    assert len(counts)==63
    largest=counts.most_common(1)[0]
    result={}
    for k in ['error','upper','useful','direct','cap']:
        by={q:sum(a[k]-b[k] for a,b in zip(x,y) if a['q']==q) for q in counts}
        total=sum(by.values())
        omit={q:(total-by[q])/(len(x)-counts[q]) for q in counts}
        values=np.asarray([v/counts[q] for q,v in by.items()])
        boot=np.random.default_rng(1216).choice(values,size=(10000,len(values))).mean(1)
        result[k]=dict(per_person=total/86,equal_item=values.mean().item(),item_ci=np.quantile(boot,[.025,.975]).tolist(),
                       exclude_largest=omit[largest[0]],min=min(omit.values()),max=max(omit.values()),omit=omit)
        print(k,[round(z,4) for z in (total/86,values.mean(),omit[largest[0]],min(omit.values()),max(omit.values()))])
    print(largest)
    (out/'report.json').write_text(json.dumps(dict(code=sha(Path(__file__)),data=sha(f),largest=largest,results=result),indent=1))
if __name__=='__main__':run(p/sys.argv[1])
