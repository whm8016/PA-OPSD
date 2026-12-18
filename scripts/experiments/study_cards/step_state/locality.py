"""Audit the spillover of a teacher reminder at each prefix of the 27 feasible paths."""
from collections import Counter,defaultdict
import numpy as np
from .io import read,write,rows,use,sha,lines
from .read_tree import validated,greedy,logprob,prefix,code,encoded
from .lesson_score import expectation
from . import ROOT,SEED
NAMES=('plain','blank','note','slotblank','slotnote')
INDEX=np.array([0]+[1]*3+[2]*9)

def combine(plain,guided,active):
    assert (plain.shape==guided.shape==(13,3)) and not active[0]
    merged=np.where(np.array(active)[INDEX,None],guided,plain)
    assert np.array_equal(merged[~np.array(active)[INDEX]],plain[~np.array(active)[INDEX]])
    logprob(merged)
    return merged

def measure(t,entry,teacher,students,active):
    y=np.array(entry['truth'])
    order=np.array(greedy(t))
    ideal=-t[prefix(y),y]
    idx=int(y@[9,3,1])
    ll=logprob(t)
    assert abs(ideal.sum()+ll[idx])<1e-6
    exp=np.stack([expectation(t,s,y)['expected'] for s in students])
    right=order==y
    nll=np.stack([-t[prefix(z),y] for z in (v['student'] for v in entry['rows'])])
    z=dict(code=code(order),exact=bool(right.all()),relation=bool(right[0]),match=bool(right[active].all()),
              residual=bool(right[~active].all()),ce=float(ideal.sum()),chance=float(np.exp(ll[idx])),
              on=exp.mean(0).tolist(),policy=float(exp.mean(0).sum()),fixed=float(nll.mean(0).sum()),
              at=float(nll[:,active].mean()),away=float(nll[:,~active].mean()))
    if teacher is not None:
        z.update(raw=teacher['greedy'],correct=teacher['greedy']==code(y))
    return z

def joint(entries,a='code'):
    sets=defaultdict(list)
    for r in entries:sets[r['i']].append(r)
    assert all(len(v)==2 for v in sets.values())
    return {k:sum(all(e['results'][k][a]==e['truth'] for e in v) for v in sets.values())
              for k in (NAMES if a=='code' else NAMES[:3])}

def delta(entries,arm0,arm1,field):
    vals=lambda e,name:e['results'][name][field]
    stats=defaultdict(list)
    for e in entries:stats[e['u']].append(float(vals(e,arm0))-float(vals(e,arm1)))
    x=np.array([np.mean(z) for z in stats.values()])
    k=len(x)
    w=np.random.default_rng(SEED).multinomial(k,np.full(k,1/k),size=4000)
    return dict(n=k,mean=float(x.mean()),ci=np.quantile(w@x/k,[.025,.975]).tolist())

def run(out,screen,check):
    src=read(use(screen,'verified.json'));rep=read(use(check,'verified.json'))
    assert rep['screen']==screen and rep['note']==src['note']=='other'
    metadata=read(use(src['panel'],'checks.json'))
    data,stats,s=validated(src['source'])
    assert s['panel']==sha(use(src['panel'],'samples.jsonl'))
    co=defaultdict(list)
    for r in rows(use(screen,'samples.jsonl')):co[(r['i'],r['order'])].append(r)
    cases=[]
    for key,v in co.items():
        assert len(v)==3 and len(set(e['model'] for e in v))==3
        one=v[0]
        y=one['truth'];active=np.array([False]+[x==0 for x in y[1:]])
        first={k:data['teacher'][key+(k if k=='plain' else 'other_'+k,)] for k in NAMES[:3]}
        tables={k:t['log'] for k,t in first.items()}
        for k in ('note','blank'):
            tables['slot'+k]=combine(tables['plain'],tables[k],active)
        students=[data[e['model']][key+('public',)]['log'] for e in v]
        assert all(e['truth']==y for e in v)
        if not active.any():continue
        ans={k:measure(t,dict(one,rows=v),first.get(k),students,active) for k,t in tables.items()}
        assert ans['slotblank']['away']==ans['slotnote']['away']==ans['plain']['away']
        assert ans['slotblank']['at']==ans['blank']['at'] and ans['slotnote']['at']==ans['note']['at']
        cases.append(dict(i=key[0],order=key[1],u=one['u'],truth=code(y),active=active.tolist(),results=ans))
    lines(out/'samples.jsonl',cases)
    assert len(cases)==30
    report=dict(n=len(cases),users=len(set(e['u'] for e in cases)),both=joint(cases),both_raw=joint(cases,'raw'),
                 scope=screen,source=src['source'],check=check,plan=sha(ROOT/'局部纠错补充约定.md'),api=0)
    for k in NAMES:
        a=[e['results'][k] for e in cases]
        report[k]={t:float(np.mean([x[t] for x in a])) for t in ('ce','chance','policy','fixed','at','away')}
        report[k].update({t:sum(x[t] for x in a) for t in ('exact','relation','match','residual')})
        if k in NAMES[:3]:report[k]['correct']=sum(x['correct'] for x in a)
        print(k,report[k])
    before=[];after=[];changes=Counter()
    for r in cases:
        a=r['results'];x=a['plain']['correct'];y=a['note']['correct']
        if x and not y:
            after.append(r['i'])
            for j,(p,q) in enumerate(zip(a['note']['raw'],r['truth'])):
                if p!=q:changes['relation' if j==0 else 'target' if r['active'][j] else 'untouched']+=1
        if y and not x:before.append(r['i'])
    report.update(harmed=after,fixed=before,where=changes)
    report['gaps']={k+'-'+t:{m:delta(cases,k,t,m) for m in ('exact','fixed','at','away','ce','chance','policy')}
         for k,t in [('slotnote','slotblank'),('slotnote','note'),('note','plain'),('note','blank'),('slotnote','plain')]}
    write(out/'verified.json',report)
    print(report['both'],report['both_raw'],changes)
