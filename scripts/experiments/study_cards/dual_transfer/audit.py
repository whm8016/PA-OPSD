"""Independently derive votes, reconstruct expected scores and test changes from the old pool."""
from .freeze import *
from ..dual_read import freeze as old
import numpy as np
from scipy.stats import rankdata
from collections import Counter
def grade(z):
    if z is None:return None
    return sum(z[k+'_score'] for k in ('history','strategy','coherence','comprehension'))/4
def recompute(r,pool,reverse=False):
    if r['blind']:return [0,0]
    candidates=[0]+[i for i in pool[1:] if r['flags'][0]['refs']==r['flags'][i]['refs']]
    a={}
    for i in candidates[:0:-1] if reverse else candidates[1:]:
        if r['hashes'][i]!=r['hashes'][0]:a.setdefault(r['hashes'][i],i)
    allowed=[0,*a.values()]
    vals=np.array([[r['math'][i],r['ped'][i]] for i in allowed])
    above=np.where((vals>vals[0]).all(axis=1))[0]
    if not len(above):return [0,0]
    ranks=rankdata(vals,axis=0)
    def sort(i):return (-min(ranks[i]),-sum(ranks[i]),-vals[i,1],-vals[i,0],r['hashes'][allowed[i]])
    p=max(a.values(),key=lambda i:(r['ped'][i],-int(r['hashes'][i],16)))
    return [p,allowed[min(above,key=sort)]]
def bootstrap(rows,v):
    levels=sorted({r['qid'] for r in rows})
    n=len(levels)
    w=np.random.default_rng(42).multinomial(n,[1/n]*n,10000)
    expanded=w[:,[levels.index(r['qid']) for r in rows]]
    sims=(expanded@np.array(v))/expanded.sum(1)[:,None]
    return dict(bounds=np.mean(v,axis=0).tolist(),ci=[float(np.quantile(sims[:,i],p)) for i,p in enumerate((.025,.975))])
def compare(items):
    by={}
    for h,score,w in items:
        if h in by:assert by[h][0]==score
        by[h]=[score,by.get(h,[None,0])[1]+w]
    lo=hi=0.
    for s,w in by.values():
        if s is None:lo+=min(w,5*w);hi+=max(w,5*w)
        else:lo+=w*s;hi+=w*s
    return [lo,hi]
def run(out):
    out.mkdir()
    receipt=BASE/'score02'
    for x in [receipt,BASE/'freeze01',BASE/'math01',BASE/'ped02',OLD/'score01',OLD/'freeze01']:verify(x)
    new=read(BASE/'freeze01/choices.jsonl')
    rows=read(receipt/'receipt.jsonl')
    oldrows=read(OLD/'score01/paired.jsonl')
    oldchoices=read(OLD/'freeze01/choices.jsonl')
    docs=read(BASE/'pack01/all.jsonl')
    prior=load(receipt/'results.json')
    chosen=[];vals=[];oldvals=[];dif=[];rel=[];q=[];worse=[];higher=[];same=0;count=0
    for r,z,t,b,c in zip(rows,new,oldrows,oldchoices,docs,strict=True):
        assert r['id']==z['id']==b['id']==t['id']==c['id']
        assert c['hashes']==z['hashes']==list(map(digest,c['texts']))
        for key,pool in POOLS.items():
            for k in ['use','reverse']:
                test=recompute(z,pool,k=='reverse')
                u=z[k][key]['choice']
                assert test==[u['on_ped'],u['dual']]
                count+=1
        q.append(z['qid'])
        picks=[recompute(z,POOLS[k])[0] for k in MAIN]
        base=(z['hashes'][0],grade(r['scores'][0]),-1)
        assert base[1]==grade(t['scores'][old.NAMES[0]])
        oldidx=b['multi'][0]['choices']['on_ped']
        assert t['source']['on_ped']==old.NAMES[oldidx]
        prev=(b['h'][oldidx],grade(t['scores'][old.NAMES[oldidx]]),-1)
        def val(j):return (z['hashes'][j],grade(r['scores'][j]),1/6)
        picks0=[val(i) for i in picks]
        vals.append(compare([base,*picks0]))
        oldvals.append(compare([base,(prev[0],prev[1],1.)]))
        dif.append(compare([prev,*picks0]))
        changed=sum(i>0 for i in picks)
        if not z['blind']:
            for i in picks:
                if not i:continue
                target=worse if z['math'][i]<z['math'][0] else higher
                target.append(compare([base,(val(i)[0],val(i)[1],1)]))
        chosen.append(dict(j=r['j']+1,q=r['qid'],switch=changed,old=oldidx,indices=picks,
                           original=base[1],old_choice=prev[1],gain=vals[-1],old_gain=oldvals[-1],new_minus_old=dif[-1]))
        same+=int(oldidx>0 and changed>0)
    assert len(rows)==140 and len(set(q))==92 and count==2800
    fresh=bootstrap(rows,vals)
    for k in ('bounds','ci'):assert np.allclose(fresh[k],prior['primary']['on_ped'][k])
    former=bootstrap(rows,oldvals)
    assert np.allclose(former['bounds'],np.array(load(OLD/'score01/results.json')['primary']['on_ped']['full']['bounds'])[:,4])
    assert len(worse)==prior['primary']['on_ped']['lower_math']
    def subset(v):return dict(n=len(v),bounds=np.mean(v,axis=0).tolist() if v else None)
    byq=[np.mean([v for v,t in zip(vals,q) if t==x],axis=0) for x in sorted(set(q))]
    without=[np.mean([v for v,t in zip(vals,q) if t!=x],axis=0) for x in sorted(set(q))]
    stats=dict(n=len(rows),q=len(set(q)),decisions=count,current=fresh,original=former,difference=bootstrap(rows,dif),
               lower=subset(worse),no_lower=subset(higher),equal=np.mean(byq,axis=0).tolist(),
               omit_min=np.min(without,axis=0).tolist(),omit_max=np.max(without,axis=0).tolist(),common=same,api=0)
    write(out/'check.jsonl',chosen);save(out/'results.json',stats)
    save(out/'done.json',dict(code=sha(Path(__file__)),source=sha(receipt/'done.json'),
                              hashes={p.name:sha(p) for p in out.iterdir()}))
    print(stats)
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
