"""Outcome-discordant pairs with both exact items and person main effects differenced out."""
from collections import defaultdict
from itertools import combinations
import numpy as np
from scipy.special import logit
from .results import groups
from .io import use,sha,write,lines,rows
from . import SEED

def pair_table(data):
    by=defaultdict(list)
    for i,e in enumerate(data):by[e['u'],e['t']].append(i)
    opt=[a for a in ('W','Q','M','T','J','O','L','D','B','G','X','XD','GBJ','GBL') if a in data[0]['p']]
    raw={a:logit([e['p'][a] for e in data]) for a in opt}
    for a,b in [('M','Q'),('D','Q'),('L','O'),('D','O'),('B','O'),('X','G'),('XD','G')]:
        if a in raw and b in raw:raw[a+'-'+b]=raw[a]-raw[b]
    fields=list(raw)
    scores=np.stack(list(raw.values()),1)
    pairs=[]
    for (u,t),group in by.items():
        for i,j in combinations(sorted(group,key=lambda k:int(data[k]['q'])),2):
            a,b=data[i],data[j]
            if a['y']==b['y']:continue
            assert a['q']!=b['q']
            val=(scores[i]-scores[j])
            pairs.append(dict(u=u,t=t,i=a['i'],j=b['i'],qa=a['q'],qb=b['q'],y=a['y'],same=a['cluster']==b['cluster'],
                              fa=a['fold'],fb=b['fold'],score=val.tolist()))
    return fields,pairs

def compute(fields,pairs,restriction,B=0):
    pools=defaultdict(lambda:[[],[]])
    for i,v in enumerate(pairs):
        if restriction=='distinct' and v['same']:continue
        k=(v['qa'],v['qb'])
        if restriction=='month':k+=(v['t'][:7],)
        if restriction in ('model','distinct'):k+=(v['fa'],v['fb'])
        pools[k][v['y']].append(i)
    ix=[];jx=[];who={};q=set()
    for k,(no,yes) in pools.items():
        if len(no)*len(yes)==0:continue
        key=k[:2];who.setdefault(key,len(who));q.update(key)
        ix.extend(np.repeat(yes,len(no)));jx.extend(np.tile(no,len(yes)))
    if not ix:return {'n':0}
    d=np.array([r['score'] for r in pairs])
    u=np.array([r['u'] for r in pairs])
    pair=np.array([who[(pairs[i]['qa'],pairs[i]['qb'])] for i in ix])
    a=u[ix];b=u[jx]
    assert np.all(a!=b)
    diff=d[ix]-d[jx]
    win=(diff>1e-9)+.5*(abs(diff)<=1e-9)
    counts=np.bincount(pair)
    total=np.stack([np.bincount(pair,w)/counts for w in win.T],1)
    fmt=lambda x:dict(zip(fields,x.tolist()))
    info=dict(n=len(a),people=len(set(a)|set(b)),items=len(q),pairs=len(who),value=fmt(total.mean(0)),
        weighted=fmt(win.mean(0)),ties=fmt((abs(diff)<=1e-9).mean(0)))
    if B and len(who)>4:
        rng=np.random.default_rng(SEED)
        primary=[t for t in ('M-Q','D-Q','L-O','D-O','X-G','XD-G') if t in fields]
        w=win[:,[fields.index(t) for t in primary]]
        m,inv=np.unique(np.r_[a,b],return_inverse=True)
        l,r=np.split(inv,2)
        uid=[];qid=[]
        for _ in range(B):
            ids=rng.integers(len(who),size=len(who))
            qid.append(total[ids].mean(0))
            mult=np.bincount(rng.integers(len(m),size=len(m)),minlength=len(m))
            weight=mult[l]*mult[r]
            den=np.bincount(pair,weight)
            valid=den>0
            if valid.any():
                scale=weight/np.maximum(den[pair],1)/valid.sum()
                uid.append(scale@w)
        info.update(ci_pairs=fmt(np.quantile(qid,[.025,.975],axis=0).T),
                ci_people=dict(zip(primary,np.quantile(uid,[.025,.975],axis=0).T.tolist())),
                draws=[len(qid),len(uid)])
    return info

def run(out,folder):
    series=groups(folder) if folder!='cold01' else {'cold':rows(use(folder,'predictions.jsonl'))}
    meta={}
    for name,data in series.items():
        fields,pairs=pair_table(data)
        lines(out/(name+'_samples.jsonl'),pairs)
        s={k:compute(fields,pairs,k,2000 if k=='distinct' else 0) for k in ['all','month','model','distinct']}
        write(out/(name+'.json'),s)
        meta[name]=dict(n_pairs=len(pairs),fields=fields,sha=sha(use(folder,'predictions.jsonl')))
        print(name,len(pairs),[(k,g.get('n'),g.get('pairs')) for k,g in s.items()])
    write(out/'checks.json',meta)
