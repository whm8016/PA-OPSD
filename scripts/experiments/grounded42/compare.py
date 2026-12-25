"""Rebuild official metrics and local reading comparisons. No calls to a provider."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys
import numpy as np
from . import R,J,SRC,read,rows,sha,lines,dump,inputs,header,qid,EXTENDED
from .cohort import check
from .readout import key,finish
from .judge import config,check_budget,deck,ledger,T,C,D,CFG,job,replay
from ..dk_joint42.analysis import NAMES,KEYS,matrix,summary
from ..dk_teacher128.compare import pair

def load_scores(arms,dev):
    config()
    sc,refs=deck.source()
    ref={x['_key']:sc._norm_text(x['content']) for x in refs}
    path=J/'final02/responses.jsonl'
    assert sha(path)==read(J/'final02/paired.json')['files']['responses']
    old=rows(path)
    assert sha(D/'baseline.jsonl')==read(D/'replay.json')['sha']
    prev={(x['id'],x['k']):x for x in rows(D/'baseline.jsonl')}
    scored={}; proofs={}
    for k in arms:
        replies=rows(key(k))
        if k in ('start','a','b'):
            data=[dict(id=v['id'],scores=v[k]['scores'],key=prev[v['id'],k]['key']) for v in old]
            assert all(v['scores']==prev[v['id'],k]['scores'] for v in data)
            proofs[k]=dict(p=path.as_posix(),sha=sha(path),reused=140)
        else:
            dirs=[p.parent for p in sorted(R.glob('score*/verified.json')) if k in read(p)['results'] and read(p)['scoring']]
            if not dirs:continue
            j=dirs[-1]; v=read(j/'verified.json'); meta=v['results'][k]; f=j/(k+'.jsonl')
            assert v['provider']==CFG and v['job_plan']==sha(j/'schedule.json')
            assert sha(f)==meta['sha'] and read(j/'schedule.json')['inputs'][k]==sha(D/f'{k}.jsonl')
            data=rows(f)
            assert meta['n']==140 and sum(bool(x['scores']) for x in data)==meta['valid']
            proofs[k]=dict(p=f.as_posix(),sha=sha(f),reused=meta['reused'])
            for rec in data:
                src=rec['record']
                if src is None:
                    assert rec['scores'] is None
                    continue
                assert rec['scores']==src['scores'] and sha(src['source'])==src['sha']
                source=Path(src['source'])
                if source==path:
                    alt=prev[rec['id'],src['k']]
                    assert src==alt and alt['key']==rec['key']
                else:
                    jobset=source.parent.parent
                    n=read(source); arm=n['slot'].rsplit('_',1)[0]
                    j0=rows(jobset/f'{arm}.jsonl')[int(n['slot'].rsplit('_',1)[1])]
                    assert (j0['id'],j0['key'])==(rec['id'],rec['key'])
                    assert replay(sc,j0,source.parent)==src
        for x,y,z in zip(dev,replies,data,strict=True):
            assert x['id']==y['id']==z['id'] and x['prediction']==y['prediction']
            assert deck.bind(sc,sc._norm_text(y['content']),ref[x['id']])==z['key']
            if z['scores']:
                assert set(z['scores'])==set(KEYS) and all(1<=t<=5 for t in z['scores'].values())
        scored[k]=data
    return scored,proofs

def annotations(arms,dev):
    labels={}; facts={}; archive={}
    for p in sorted(R.glob('blind*/result.json')):
        h=p.parent
        if not set(arms)&set(read(p)['hashes']):continue
        finish(h)
        for k,v in read(p)['hashes'].items():
            if k not in arms:continue
            assert k not in labels
            f=h/(k+'.jsonl')
            assert sha(f)==v
            labels[k]=rows(f)
            facts[k]=[x for x in rows(h/'details.jsonl') if x['arm']==k]
            assert [x['id'] for x in labels[k]]==[x['id'] for x in dev]==[x['id'] for x in facts[k]]
            archive[k]=dict(p=f.as_posix(),sha=v,lock=sha(h/'lock.json'),binding=sha(h/'binding.json'))
    return labels,facts,archive

def flags(code):
    z=set(code)
    bad=bool(z&set('HOK'))
    step='P' in z and 'D' not in z
    d={s:int(s in z) for s in 'HOKBLPMUWD'}
    d.update(wrong_facts=int(bad),supported=int(not bad and 'L'in z),
        grounded=int(not bad and 'L'in z and 'B' not in z),
        step=int(step),safe_step=int(step and not bad),strict_step=int(step and not bad and 'B' not in z),
        cautious_step_link=int(step and not bad and 'B' not in z and 'L' in z))
    return d

@lru_cache(maxsize=30)
def weights(q):
    # Exactly the same 20,000 question-level resamples as dk_teacher128.compare.bootstrap.
    ks=sorted(set(q)); index={k:i for i,k in enumerate(ks)}
    qs=np.array([index[k] for k in q])
    n=np.bincount(qs)
    w=np.zeros((20000,len(ks)),np.int32)
    draws=np.random.default_rng(42).integers(0,len(n),size=w.shape)
    np.add.at(w,(np.arange(len(w))[:,None],draws),1)
    denom=w@n
    assert np.all(denom>0)
    return qs,w,denom

def contrast(a,b,q):
    if not np.isfinite(a-b).all():return pair(a,b,list(q))
    ds=a-b
    qs,w,denom=weights(tuple(q))
    estimates=np.einsum('ij,j->i',w,np.bincount(qs,weights=ds))/denom
    mean=float(ds.mean())
    return dict(n=len(ds),compared=len(ds),mean=mean,all_bounds=[mean,mean],ci=np.quantile(estimates,[.025,.975]).tolist(),
                win=int(sum(ds>0)),tie=int(sum(ds==0)),loss=int(sum(ds<0)))

PAIRS=[('a','start'),('b','a'),('rawce','a'),('b','rawce'),('clean','b'),('cleance','rawce'),
       ('clean','cleance'),('math','clean'),('state','math'),('evolve','state'),('trim','b'),
       ('clean','trim'),('state','clean'),('evolve','clean'),('evolve','cleance'),('state','cleance'),
       ('math','cleance'),('cleance','b'),('process','state'),('process','clean'),('process','cleance')]
LOCAL_TEXT={'P','M','U','W','D','step','safe_step','strict_step','cautious_step_link'}

def groups(dev,ex):
    q=np.array([qid(x) for x in dev])
    im=np.array(['image_' in header(x) for x in dev])
    assert len(set(q))==92 and len(dev)==140 and im.sum()==54
    without=lambda ii:~np.isin(np.arange(1,141),ii)
    fit=ex['groups']['fit'];pool=ex['groups']['pool']
    rr=ex['dev_repeat'];tt=fit['same_template']
    parts=dict(text=~im,images=im,no_repeat=without(rr),no_template=without(tt),neither=without(rr+tt),
        no_fit_card=without(fit['dev_in_card']),no_pool_card=without(pool['dev_in_card']),
        strict_exposure=without(rr+tt+pool['dev_template_in_card']+fit['dev_template_in_card']))
    return q,parts

def compare(folder,arms):
    assert len(arms)==len(set(arms)) and set(arms)<=set(EXTENDED)
    assert folder.name.isalnum()
    folder.mkdir()
    arms=['start','a','b',*arms]
    a,b,dev=inputs()
    ex=check()
    q,cohorts=groups(dev,ex)
    scored,files=load_scores(arms,dev)
    labels,facts,masked=annotations(arms,dev)
    mat={k:matrix(v) for k,v in scored.items()}
    for k,ref in [('start',3.1910714285714286),('b',3.2964285714285713),('a',3.1714285714285713)]:
        assert abs(mat[k][:,0].mean()-ref)<1e-12
    by={k:rows(key(k)) for k in arms}
    stats={};lm={}
    points=[]
    for i,x in enumerate(dev):
        item=dict(i=i+1,id=x['id'],q=qid(x),image=bool(cohorts['images'][i]),prediction=x['prediction'])
        for k in arms:
            y=by[k][i]
            assert all(y[l]==by['start'][i][l] for l in ['id','prediction','prompt'])
            item[k]=dict(content=y['content'],tokens=len(y['tokens']),scores=scored[k][i]['scores'] if k in scored else None,
                         mark=labels[k][i] if k in labels else None,detail=facts[k][i] if k in labels else None)
        points.append(item)
    lines(folder/'answers.jsonl',points)
    for k,ys in by.items():
        t=[len(r['tokens']) for r in ys]
        v=dict(n=len(ys),cap=t.count(192),empty=sum(not x['content'].strip() for x in ys),tokens=float(np.mean(t)),
               median=float(np.median(t)),chars=float(np.mean([len(y['content']) for y in ys])),sha=sha(key(k)))
        if k in mat:
            m=mat[k]
            v.update(ok=int(np.isfinite(m[:,0]).sum()),mean=summary(m),subsets={s:summary(m[mask]) for s,mask in cohorts.items()})
        if k in labels:
            f=[flags(x['code']) for x in labels[k]]
            lm[k]={s:np.array([r[s] for r in f],float) for s in f[0]}
            c={s:int(r.sum()) for s,r in lm[k].items()}
            assert sum(c[s] for s in 'PMUW')==86
            v.update(local=c,reference={s:sum(bool(x[s]) for x in facts[k]) for s in
                    ['visible','outside','recoverable','never','tied','generic_cue','praise_candidates']})
            if k in mat:
                # Descriptive for this set of replies, never a substitute for a paired contrast.
                v['conditional']={}
                for s in ('wrong_facts','safe_step','M','step','B','supported','grounded'):
                    ix=lm[k][s].astype(bool)
                    v['conditional'][s]=dict(n=int(ix.sum()),score=summary(mat[k][ix]))
        stats[k]=v
        print(k,'mean',round(v['mean']['mean4'],4) if k in scored else None,'tokens',v['tokens'],'cap',v['cap'],v.get('local'))
    pairs={};local={}
    order=list(dict.fromkeys(PAIRS+[(k,'start') for k in arms if k!='start']+[(k,'b') for k in arms[3:]]))
    for x,y in order:
        name=x+'-'+y
        if x in mat and y in mat:
            z={s:contrast(mat[x][:,j],mat[y][:,j],q) for j,s in enumerate(NAMES)}
            for s,m in cohorts.items():
                z[s]=contrast(mat[x][m,0],mat[y][m,0],q[m])
            d=mat[x][:,0]-mat[y][:,0]
            if np.isfinite(d).all():
                z['question_balanced']=float(np.mean([d[q==k].mean() for k in sorted(set(q))]))
                z['drop_one']=[float(fn([d[q!=k].mean() for k in set(q)])) for fn in (min,max)]
            if x=='b' and y=='a':assert z['mean4']==pair(mat[x][:,0],mat[y][:,0],list(q))
            pairs[name]=z
            print(name,round(z['mean4']['mean'],4) if z['mean4']['mean'] is not None else None,z['mean4']['ci'])
        if x in lm and y in lm:
            local[name]={}
            for s in lm[x]:
                ix=cohorts['text'] if s in LOCAL_TEXT else np.ones(140,bool)
                local[name][s]=contrast(lm[x][s][ix],lm[y][s][ix],q[ix])
    extra={}
    if {'clean','cleance','rawce','b'}<=set(mat):
        for j,s in enumerate(NAMES):
            f=mat['clean'][:,j]-mat['cleance'][:,j]
            g=mat['b'][:,j]-mat['rawce'][:,j]
            if np.isfinite(f-g).all():extra[s]=contrast(f,g,q)
    old=rows(J/'blind01/judgments.jsonl')
    disagreements=[]
    if 'b'in labels:
        for h in old:
            i=h['i']; now=labels['b'][i-1]
            assert now['q']==h['q'] or str(h['q'])==now['q']
            c=now['code']
            normalized='D' if c[0]=='P' and 'D'in c else c[0]+('D' if 'D'in c else '')
            if h['b']['mark']!=normalized:
                disagreements.append(dict(i=i,prior=h['b'],current=now,content=points[i-1]['b']['content']))
        lines(folder/'differences.jsonl',disagreements)
    n,r=check_budget()
    m=dict(stats=stats,pairs=pairs,local=local,interaction=extra,scored=files,annotations=masked,disagreements=len(disagreements),
           cohorts={s:int(ix.sum()) for s,ix in cohorts.items()},answers=sha(folder/'answers.jsonl'),provider=CFG,
           teacher=ledger(T),content=ledger(C),calls=n+128,retries=r,source=sha(SRC/'compare.py'),
           groups=arms,notes='Content only, fixed diagnosis and strategy, simple cluster percentile intervals. No sealed data.')
    dump(folder/'stats.json',m)
    return m

if __name__=='__main__':
    out,*args=sys.argv[1:]
    assert out.isalnum()
    compare(R/out,args)
