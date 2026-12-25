"""Matched analysis. Same question, CP draft and both clauses, only adapter/teacher evidence differs."""
from .common import *
from .score import paired,category
from collections import defaultdict,Counter
from .focus import PLAN
import math
def run(out,joint,base,fresh):
    checks=[read(use(k,'verified.json')) for k in (joint,base)]
    assert all(z['mode']=='full' and z['ok'] and not z['updates'] for z in checks)
    assert checks[0]['panel']==checks[1]['panel'] and checks[0]['worker']==checks[1]['worker']
    assert [t['teacher_mode'] for t in checks]==['joint','base']
    assert all(v['n']==224 for v in checks)
    groups=defaultdict(dict)
    for k,t in zip((joint,base),checks):
        for r in rows(use(k,'samples.jsonl')):
            groups[r['idx']][t['teacher_mode']+r['arm']]=r
    old=rows(use(fresh,'samples.jsonl'))
    for x in old:
        if x['k'] not in ('p','e'):continue
        assert groups[x['idx']]['jointP']['k']==x['k']
        groups[x['idx']]['old'+x['arm']]=x
    assert len(groups)==28 and all(len(r)==11 for r in groups.values())
    probe=read(ROOT/checks[0]['source']/'payload/bind.json')['origin']
    panel=read(use(probe,'info.json'));assert panel['plan']==sha(ROOT/PLAN)
    assert read(use(fresh,'verified.json'))['panel']==panel['panel']
    obs={x['real']:x for x in rows(use(probe,'samples.jsonl'))}
    rows0=[];audit=[]
    for i,r in groups.items():
        z=obs[i];p=r['jointP'];assert all(t['q']==p['q'] and t['k']==p['k'] for t in r.values())
        rows0.append(dict(idx=i,q=p['q'],k=p['k'],cluster=p['cluster'],draft=z['draft_text'],statement=z['statement'],summaries=r))
    comp={}
    for name,filter0 in [('all',lambda t:True),('p',lambda t:t['k']=='p'),('e',lambda t:t['k']=='e')]:
        entries=[v for v in rows0 if filter0(v)]
        ss={}
        for left,right in [('base'+v,'joint'+v) for v in 'PNMS']+[('joint'+v,'old'+v) for v in 'PNM']:
            pairs=[]
            for z in entries:
                r=z['summaries'];a,b=r[left],r[right]
                # Do not compare log-probability scales across different candidates.
                delta=dict(idx=z['idx'],q=z['q'],cluster=z['cluster'],k=z['k'],left=left,right=right,
                       preferred=int(a['margin']>0)-int(b['margin']>0),flip=category(b['margin'],a['margin']))
                if not right.startswith('old'):
                    delta.update(margin=a['margin']-b['margin'],prob=a['prob']-b['prob'],stable=a['both']-b['both'])
                pairs.append(delta)
            fields=['preferred'] if right.startswith('old') else ['preferred','margin','prob','stable']
            ss[left+'-'+right]=paired(pairs,fields)|{'flip':dict(Counter(t['flip'] for t in pairs))}
            if name=='all':audit+=pairs
        comp[name]=ss
    oldg=defaultdict(dict)
    for x in old:
        if x['k']!='empty':oldg[x['idx']][x['arm']]=x
    assert len(oldg)==32
    quality={}
    for d in ('e','p','u','all'):
        z=[t for t in oldg.values() if d=='all' or t['P']['k']==d]
        quality[d]=dict(n=len(z),both_positive=sum(x['M']['valid']>x['P']['valid'] and x['M']['invalid']>x['P']['invalid'] for x in z),
          correct_only=sum(x['M']['valid']>x['P']['valid'] and x['M']['invalid']<x['P']['invalid'] for x in z))
    lines(out/'samples.jsonl',rows0);lines(out/'diffs.jsonl',audit)
    write(out/'report.json',dict(controlled=comp,old=quality))
    write(out/'info.json',dict(joint=joint,base=base,fresh=fresh,plan=sha(ROOT/PLAN),n=28,api=0,steps=0))
    for k,v in comp.items():print(k,{a:b['flip'] for a,b in v.items()})
