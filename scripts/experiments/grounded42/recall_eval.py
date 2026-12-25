"""Per-person and per-question uncertainty for the controlled outcome continuation."""
from collections import defaultdict,Counter
import sys,math
import numpy as np
from . import R,SRC,read,rows,dump,lines,sha
from .recall import S,FORM,verify
from .compare import contrast,PAIRS

def readout(u,sign):
    a,b=u['logit'];gap=a-b
    assert sign in (1,-1)
    return dict(target=sign,yes=a,no=b,gap=gap,margin=gap*sign,
        hit=int(gap*sign>0),tie=int(gap==0),mass=math.exp(a-u['logz'])+math.exp(b-u['logz']))

def one(t,r,mode):
    assert t['i']==r['i']
    keep=defaultdict(dict)
    for x,u in zip(t['truth'],r['scores'],strict=True):
        assert all(x[k]==u[k] for k in ('s','mode','j'))
        if x['mode']!=mode:continue
        d=keep[x['j']]
        assert x['s'] not in d
        d[x['s']]=readout(u,x['target'])
        d['id']=x['old']
    for j,d in keep.items():
        if j in t['pair']:
            a,b=d['real'],d['flip']
            assert a['target']==-b['target']
            d.update(delta=a['margin']+b['margin'],both=a['hit']*b['hit'],increases=int(a['margin']>-b['margin']))
        else:assert 'flip' not in d
    assert len(keep)==len(t['used'])
    return dict(i=t['i'],q=t['q'],answers=list(keep.values()))

def averages(z):
    answer=z['answers']
    if not answer:return {}
    real=[x['real'] for x in answer]
    v={f:float(np.mean([a[f] for a in real])) for f in ('margin','hit','mass','tie')}
    for sign,k in [(1,'correct'),(-1,'incorrect')]:
        cases=[a['hit'] for a in real if a['target']==sign]
        if cases:v[k]=float(np.mean(cases))
    paired=[x for x in answer if 'flip' in x]
    if paired:
        assert len(paired)==2
        v.update({k:float(np.mean([a[k] for a in paired])) for k in ('delta','both','increases')})
        v['factual']=float(np.mean([a['real']['hit'] for a in paired]))
        v['exchanged']=float(np.mean([a['flip']['hit'] for a in paired]))
        v['both_records']=float(all(a['both'] for a in paired))
        v['factual_both']=float(all(a['real']['hit'] for a in paired))
    return v

def summarized(allrows):
    summary={}
    natural=[a['real'] for r in allrows for a in r['answers']]
    both=[z for r in allrows for z in r['answers'] if 'flip' in z]
    assert len(natural)==360 and len(both)==220 and len(allrows)==140
    for name,points in [('all',natural),('correct',[a for a in natural if a['target']==1]),
        ('wrong',[a for a in natural if a['target']==-1]),('paired',[a['real'] for a in both]),
        ('swapped',[a['flip'] for a in both])]:
        summary[name]=dict(n=len(points),ties=sum(p['tie'] for p in points),hit=sum(p['hit'] for p in points),
            yes=sum(p['gap']>0 for p in points),mass=float(np.mean([p['mass'] for p in points])))
    summary['responses']=dict(n=len(both),both=sum(a['both'] for a in both),
        increases=sum(a['increases'] for a in both),decreases=sum(a['delta']<0 for a in both),
        flat=sum(a['delta']==0 for a in both))
    return summary

def paired(a,b=None):
    fields=['hit','correct','incorrect','tie','mass','margin','delta','both','increases','factual','exchanged','both_records','factual_both']
    summary={}
    for k in fields:
        vs=[(z['q'],z['average'][k],0 if b is None else b[i]['average'][k]) for i,z in enumerate(a) if k in z['average']]
        q,first,second=zip(*vs)
        summary[k]=dict(questions=len(set(q)),**contrast(np.array(first),np.array(second),q))
    assert summary['hit']['n']==136 and summary['both']['n']==110
    return summary

def main(tag,out):
    j=R/tag;verify(j)
    ok=read(j/'verified.json')
    assert ok['n']==140 and ok['first_replayed'] and sha(S/'labels.jsonl')==read(S/'plan.json')['labels']
    targets=rows(S/'labels.jsonl')
    dest=R/out;dest.mkdir()
    terms={};arms=ok['arms']
    for mode in FORM:
        data={};metrics={}
        for arm in arms:
            replies=rows(j/'result'/(arm+'.jsonl'))
            rec=[one(t,r,mode) for t,r in zip(targets,replies,strict=True)]
            for x in rec:x['average']=averages(x)
            f=dest/(mode+'_'+arm+'.jsonl')
            lines(f,rec);data[arm]=rec
            metrics[arm]=dict(sha=sha(f),records=summarized(rec),students=paired(rec))
            y=metrics[arm]
            print(mode,arm,y['records']['all']['hit'],y['records']['wrong']['hit'],y['records']['responses'],
                'mass',round(y['students']['mass']['mean'],4),'change',round(y['students']['delta']['mean'],3))
        cs={}
        for a,b in dict.fromkeys(PAIRS+[(a,'start') for a in arms if a!='start']):
            if a in data and b in data:cs[a+'-'+b]=paired(data[a],data[b])
        terms[mode]=dict(arms=metrics,pairs=cs)
    dump(dest/'summary.json',dict(source=sha(j/'verified.json'),inputs=sha(S/'plan.json'),mode=terms,arms=arms,
        forward=140,retained=136,swapped=110,code=sha(SRC/'recall_eval.py'),updates=0,api=0))
if __name__=='__main__':main(*sys.argv[1:])
