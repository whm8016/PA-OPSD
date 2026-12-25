"""Cross-check archived blind flags and new scores. Neither judge supplies human labels."""
from pathlib import Path
from collections import Counter
import json,sys
from .prepare import get,many,save,sha,write,NAMES
from ..grounded42 import PANEL,G
from ..main24 import DEV,FIT,R as M
from ..correction22 import P,qid,R

def verify(dest,src):
    a,b=many(P/'fit.jsonl'),many(P/'dev.jsonl')
    fixed=get(PANEL)
    parent=get(G/'uniform/config.json')['ids']
    assert fixed['fit']==[x['id'] for x in a]==[x['id'] for x in many(FIT)]
    assert [x['id'] for x in b]==[x['id'] for x in many(DEV)] and {r['id'] for r in b}==set(fixed['dev'])
    assert len(set(parent))==420 and set(fixed['fit'])<=set(parent)
    assert len(set(fixed['fit']))==128 and len(set(fixed['dev']))==140
    assert not {k.split('|')[0] for k in parent}&{k.split('|')[0] for k in fixed['dev']}
    assert not set(map(qid,a))&set(map(qid,b))
    panel=many(dest/'scores.jsonl')
    data={x['uid']:x['data'] for x in many(src/'jobs.jsonl')}
    old=R/'repeat01';start=M/'baselines01'
    evidence=[];counts={}
    for name in ('demo','ce','M1','M2'):
        p=(old if name in ('demo','ce') else start)/(name+'.jsonl')
        h=(get(old/'verified.json')['records'][name] if p.parent==old else get(start/'verified.json')['results'][name]['sha'])
        assert sha(p)==h
        rows=many(p);selected=[]
        for r,y in zip([v for v in panel if v['arm']==name],rows,strict=True):
            assert (r['id'],r['image'])==(y['id'],y['image'])
            if p.parent==old:assert data[r['uid']]['MODEL']==y['reply']
            if r['image']:continue
            bad=y['error'] if p.parent==old else y['local']['M']
            if bad:
                selected.append(r['ic'])
                if (r['ic'] or 0)>=4:
                    evidence.append(dict(r,prior=y.get('why',y['code']),**data[r['uid']]))
        counts[name]=dict(text=86,flagged=len(selected),null=selected.count(None),
            high=sum((v or 0)>=4 for v in selected),distribution=[selected.count(j) for j in range(1,6)])
    assert [x['flagged'] for x in counts.values()]==[40,25,26,34]
    write(dest/'disagreements.jsonl',evidence)
    save(dest/'checks.json',dict(prior_ai=counts,fit=128,train_questions=len(set(map(qid,a))),dev=140,
         pool=420,questions=92,fit_overlap_dev=0,current_question_overlap=0,panel_sha=sha(PANEL)))
    print(counts)
if __name__=='__main__':verify(Path(sys.argv[1]),Path(sys.argv[2]))
