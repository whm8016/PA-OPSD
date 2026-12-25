"""Post hoc audit of what changes before the first marked clause, on archived teacher replays."""
from collections import Counter
from pathlib import Path
import sys,math,re
import numpy as np
from . import R,sha,rows,read,lines,dump
from .compare import contrast
from ..tutor_harness20.design import tokenizer

PLAN=R/'开头与过程提醒补充.md'


def difference(u,key,end):
    v=[np.array(u[k][key]['lp'][:end],float) for k in ('process','plain')]
    assert len(v[0])==len(v[1])==end and end>0
    return v[0]-v[1]


def sample(ctrl):
    h=R/ctrl
    src=read(h/'stats.json')
    j=R/src['run'][1]
    assert src['verified'][1]==sha(j/'verified.json') and src['source']==sha(h/'rows.jsonl')
    assert (src['anchor_matches'],src['decision']['train'])==(128,None)
    assert read(j/'verified.json')['sha']==sha(j/'result/measurements.jsonl')
    assert sha(j/'payload/probe.jsonl')==read(R/'focused01/locked.json')['probe']
    assert read(R/'experience01/locked.json')['boundaries']==sha(R/'experience01/boundaries.jsonl')
    tok=tokenizer()
    data=[]
    for z,x,y,w in zip(rows(h/'rows.jsonl'),rows(j/'payload/probe.jsonl'),rows(j/'result/measurements.jsonl'),
                       rows(R/'experience01/boundaries.jsonl'),strict=True):
        assert x['id']==y['id']==z['id']==w['id'] and w['i']==z['i']==x['i']==y['i']
        assert z['risk']==w['risk'] and z['q']==w['q']
        u=y['conditions']
        assert len(u['plain']['prompt'])==len(u['process']['prompt']) and u['plain']['prompt']!=u['process']['prompt']
        a,b=x['sample'][:8],x['target'][:8]
        assert len(a)==len(b)==8 and a!=b
        v=difference(u,'sample',8);t=difference(u,'target',8)
        for seq,key in [(v,'head'),(t,'first8')]:
            assert math.isclose(seq.mean(),z['arms']['process'][key]-z['arms']['plain'][key],abs_tol=1e-10)
        first=w['bad']['start'] if w['bad'] else None
        r=dict(i=x['i'],q=z['q'],risk=w['risk'],position=first+1 if first is not None else None,
               sample=tok.decode(a),demonstration=tok.decode(b),same_start=a[0]==b[0],
               two_leads=[tok.decode(a[:1]),tok.decode(b[:1])],
               sampled=float(v.mean()),revised=float(t.mean()),gap=float((t-v).mean()),prefix=None)
        if first is not None:
            r['prefix']=float(difference(u,'sample',first).mean())
            r['preceding']=tok.decode(x['sample'][:first])
            r['marked']=w['bad']['fragment']
            if x['i']==34:
                assert first==17 and tok.decode(x['sample'][16:17])=='非常'
                r['before_degree']=float(difference(u,'sample',16).mean())
                r['at_degree']=float(difference(u,'sample',17)[-1])
                r['after_degree']=float(difference(u,'sample',18)[-1])
                assert math.isclose(r['after_degree'],z['arms']['process']['first']-z['arms']['plain']['first'])
        data.append(r)
    assert len(data)==128
    return data


def group(x):
    d={}
    for field in ('gap','revised','sampled','prefix'):
        parts=[r for r in x if r[field] is not None]
        if not parts:continue
        scores=np.array([r[field] for r in parts])
        q=[r['q'] for r in parts]
        d[field]=dict(q=len(set(q)),**contrast(scores,np.zeros_like(scores),q))
    return d


def run(ctrl,tag):
    assert ctrl.isalnum() and tag.isalnum()
    data=sample(ctrl)
    groups=dict(all=data,flagged=[r for r in data if r['position']],process=[r for r in data if r['risk']=='过程'],
                late=[r for r in data if r['position'] and r['position']>8],
                same=[r for r in data if r['same_start']],different=[r for r in data if not r['same_start']])
    assert [len(v) for v in groups.values()]==[128,56,20,49,26,102]
    assert all(r['position']>8 for r in groups['process'])
    panel={k:group(v) for k,v in groups.items()}
    for k,p in panel.items():
        print(k,*[str(f)+' '+','.join(f'{m:.5f}' for m in [d['mean'],*d['ci']]) for f,d in p.items()])
        assert abs(p['gap']['mean']-(p['revised']['mean']-p['sampled']['mean']))<1e-10
    report=R/'processread02/verified.json'
    assert read(report)['source']==sha(R/ctrl/'stats.json')
    d=R/tag;d.mkdir()
    lines(d/'rows.jsonl',data)
    dump(d/'verified.json',dict(program=sha(Path(__file__)),plan=sha(PLAN),control=sha(R/ctrl/'stats.json'),
        supplemental=sha(report),data=sha(d/'rows.jsonl'),first_words=[dict(Counter(r['two_leads'][i] for r in data))
            for i in [0,1]],groups=panel,model_calls=0,training=0,api=0))
    print(data[33])


if __name__=='__main__':run(*sys.argv[1:])
