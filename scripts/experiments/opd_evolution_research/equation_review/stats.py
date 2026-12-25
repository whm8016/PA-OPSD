"""Paired analysis. Fixed divisor over all drafts. Never treat repeated examples as new learners."""
from .common import *
import numpy as np
from collections import defaultdict,Counter
from functools import lru_cache

@lru_cache(maxsize=12)
def weights(n,trials=10000):
    return np.random.default_rng(1218).integers(0,n,(trials,n),dtype=np.int16)
def clustered(records,fn):
    if not records:return dict(n=0,qs=0,clusters=0,mean=None,ci=None)
    q=defaultdict(list)
    for t in records:q[(t['cluster'],t['q'])].append(float(fn(t)))
    agg=defaultdict(list)
    for (cid,key),v in sorted(q.items()):agg[cid].append(sum(v)/len(v))
    a=np.asarray([np.mean(v) for _,v in sorted(agg.items())])
    n=len(a)
    est=a[weights(n)].mean(axis=1)
    return dict(n=len(records),qs=len(q),clusters=n,mean=float(a.mean()),ci=np.quantile(est,[.025,.975]).tolist() if n>1 else None)
def delta(rows,fn,gn):
    return dict(**clustered(rows,lambda t: float(fn(t))-float(gn(t))),
                win=sum(bool(fn(t) and not gn(t)) for t in rows),
                lose=sum(bool(gn(t) and not fn(t)) for t in rows),
                both=sum(bool(gn(t) and fn(t)) for t in rows),
                neither=sum(not(gn(t) or fn(t)) for t in rows))
def compact(mat):
    return {a:v for a,v in mat.items() if a not in ('raw','root','parsed','logp','unit_logp','greedy_teacher_forced')}
def valid(t,view):
    return t['draft'] if view=='draft' else t['results'][view]
def summarize(g,views):
    out={}
    for v in ['draft']+views:
        vals=[valid(t,v) for t in g]
        counts=Counter(w['reason'] for w in vals)
        out[v]=dict(n=len(g),raw=sum(w['correct'] for w in vals),errors=counts,cap=sum(w['cap'] for w in vals),
             extra=sum(w['extra'] for w in vals),**{'estimate':clustered(g,lambda t:valid(t,v)['correct'])})
        if v=='draft' or not g:continue
        out[v].update(against_draft=delta(g,lambda t:valid(t,v)['correct'],lambda t:t['draft']['correct']),
                 canonical=sum(w['canonical'] for w in vals),
                 mean_logp=clustered(g,lambda t:valid(t,v)['logp']),
                 per_token=clustered(g,lambda t:valid(t,v)['unit_logp']))
    for left in views:
        for right in views:
            if left==right:continue
            key=left+'-'+right
            out[key]=delta(g,lambda t:valid(t,left)['correct'],lambda t:valid(t,right)['correct'])
            if left=='M' or right=='P':
                out[key]['logp']=clustered(g,lambda t:valid(t,left)['logp']-valid(t,right)['logp'])
                out[key]['unit']=clustered(g,lambda t:valid(t,left)['unit_logp']-valid(t,right)['unit_logp'])
                out[key]['strict']=delta(g,lambda t:good(valid(t,left)),lambda t:good(valid(t,right)))
                out[key]['conflicts']=dict(
                    higher_wrong=sum(valid(t,left)['logp']>valid(t,right)['logp'] and not valid(t,left)['correct'] for t in g),
                    higher_harmed=sum(valid(t,left)['logp']>valid(t,right)['logp'] and not valid(t,left)['correct'] and valid(t,right)['correct'] for t in g),
                    lower_fixed=sum(valid(t,left)['logp']<valid(t,right)['logp'] and valid(t,left)['correct'] and not valid(t,right)['correct'] for t in g))
    return out
def good(v):return v['correct'] and not v['cap'] and not v['extra']
def run(out,check):
    config=read(use(check,'verified.json'))
    assert config['pass']
    data=rows(use(check,'samples.jsonl'))
    assert len(data)==config['n']*2
    views=list(data[0]['results'])
    rows_out=[]
    for r in data:
        a=r['results']['M'];b=r['results']['P']
        rows_out.append(dict(i=r['i'],u=r['u'],q=r['q'],cluster=r['cluster'],source=r['stochastic'],
                    observed=r['draft']['reason'],draft=r['draft']['raw'],manual=r['reference'],role=r['role'],body=r['body'],
                    outputs={k:w['raw'] for k,w in r['results'].items()},passes={k:w['correct'] for k,w in r['results'].items()},
                    logp_change=a['logp']-b['logp'],gain=int(a['correct'])-int(b['correct'])))
    lines(out/'samples.jsonl',rows_out)
    parts={'all':data,'ok':[t for t in data if t['draft']['correct']],
      'wrong':[t for t in data if t['draft']['reason'] in ('wrong','identity','inconsistent')],
      'other':[t for t in data if t['draft']['reason'] not in ('wrong','identity','inconsistent','ok')],
      'greedy':[t for t in data if not t['stochastic']],
      'sample':[t for t in data if t['stochastic']]}
    parts.update({k:[t for t in data if t['group']==k] for k in sorted(set(t['group'] for t in data))})
    ag={k:summarize(v,views) for k,v in parts.items()}
    write(out/'stats.json',ag)
    write(out/'verified.json',dict(source=check,raw=sha(use(check,'samples.jsonl')),n=len(data),api=0,trial=10000,seed=1218))
    for key,w in ag.items():
        print(key,len(parts[key]),{v:w[v]['raw'] for v in ['draft']+views},w['M-P']['mean'],w['M-P']['ci'])
