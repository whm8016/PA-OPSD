"""Exact derivative (prob_s - prob_t) / length for sampled positions, especially natural stops.
This is a logit-space partial derivative, not the effect of the total optimizer step.
"""
from .common import *
from collections import defaultdict
import math,statistics as st
def avg(v):
    return math.fsum(v)/len(v) if v else None
def run(out,*trials):
    data=[];sums={};arms=defaultdict(list)
    for trial in trials:
        cert=read(use(trial,'verified.json'))
        assert cert['mode']=='formal' and cert['ok'] and cert['updates']==24
        b,root,_,_=audit_gpu(cert['stage'])
        records=rows(root/'rollouts.jsonl')
        for z in records:
            n=len(z['tokens']);s=z['student_logp'];t=z['teacher_logp']
            assert len(s)==len(t)==n and z['ended']==(z['tokens'][-1] in (151645,151643))
            assert all(math.isfinite(p) and p<=0 for p in s+t)
            w=(1-z['a'])/(b['batch']*n)
            # Positive pull points toward the emitted token in a direct descent step on its logit.
            pull=[math.exp(c)-math.exp(a) for a,c in zip(s,t)]
            finish=bool(z['ended']);rest=pull[:-1] if finish else pull
            k=z['key'];assert z['a']==(1. if k.startswith('ce_') else .5)
            x=dict(key=k,idx=z['idx'],u=z['u'],q=z['q'],step=z['step'],n=n,ended=finish,
                weight=w,pull=avg(rest),pull_scaled=w*avg(rest) if rest else None,
                kl=z['kl'],ce=z['ce'],supplied=sum(a>0 for a in rest),log_mean=avg([v-u for v,u in zip(t,s)]))
            if finish:x.update(stop=pull[-1],student_stop=math.exp(s[-1]),teacher_stop=math.exp(t[-1]),scaled_stop=w*pull[-1])
            arms[k].append(x);data.append(x)
    for k,g in arms.items():
        assert len(g)==32 and len(set(z['idx'] for z in g))==len(g)
        sums[k]={}
        for title,fn in [('all',lambda r:True),('early',lambda r:r['step']<=4),('late',lambda r:r['step']>4)]:
            rows0=[x for x in g if fn(x)]
            stop=[x for x in rows0 if x['ended']]
            vals={key:avg([z[key] for z in stop]) for key in ('student_stop','teacher_stop','stop','scaled_stop')}
            u={key:avg([z[key] for z in rows0]) for key in ('n','pull','kl','ce','log_mean')}
            sums[k][title]=dict(n_rows=len(rows0),n_stop=len(stop),
                toward=sum(z['scaled_stop']>0 for z in stop),away=sum(z['scaled_stop']<0 for z in stop),
                tie=sum(z['scaled_stop']==0 for z in stop),**vals,**u)
    for k,t in sums.items():
        print(k,[(x,v['n_stop'],v['toward'],v['away'],round(v['stop'],3),round(v['n'],1)) for x,v in t.items()])
    lines(out/'samples.jsonl',data)
    write(out/'summary.json',sums)
    write(out/'info.json',dict(teacher='joint',sources=trials,n=len(data),api=0,steps=0,
        readout='local derivative at observed terminal token, conditioned on ending, no causal attribution'))
