"""Paired finite-pool estimators. Student weights and missing receipts stay coupled."""
from .freeze import *
from .receipts import attach,vector
from ..dual_read.evaluate import interval,paircheck
from ..harness.cross_scores import exact,KEYS
from collections import Counter
import numpy as np

def bern(z,a):
    if a=='coin':return z['pool']
    return [z['choice'][a]]
def contrast(r,pools,a,b,side='use'):
    w=Counter();valid=[];changed=dropped=0;wl=[0,0,0]
    for pool in pools:
        z=r[side][pool]
        xx=bern(z,a);yy=bern(z,b) if b else []
        for i in xx:w[r['sources'][i]]+=1/len(xx)
        for i in yy:w[r['sources'][i]]-=1/len(yy)
        if yy:
            for i in xx:
                for j in yy:
                    if r['hashes'][i]!=r['hashes'][j]:
                        changed+=1/(len(xx)*len(yy))
                        dropped+=int(r['math'][i]<r['math'][j])/(len(xx)*len(yy))
        if all(r['scores'][i] is not None for i in xx+yy):
            v=np.mean([vector(r['scores'][i]) for i in xx],axis=0)
            if yy:
                v-=np.mean([vector(r['scores'][i]) for i in yy],axis=0)
                wl[int(1-np.sign(v[4]))]+=1
            valid.append(v)
    lo=np.zeros(6);hi=np.zeros(6)
    for source,c in w.items():
        t=r['scores'][NAMES.index(source)]
        if t is None:
            lo+=min(c,5*c);hi+=max(c,5*c)
        else:
            lo+=vector(t)*c;hi+=vector(t)*c
    return np.array([lo,hi])/len(pools),valid,wl,changed,dropped

def study(rows,pools,a,b='parent',side='use'):
    diffs=[];valid=[];wl=np.zeros(3,dtype=int);total=low=0
    for r in rows:
        bounds,ok,hits,n,drop=contrast(r,pools,a,b,side)
        diffs.append(bounds);valid.extend(ok);wl+=hits;total+=n;low+=drop
    diffs=np.asarray(diffs)
    t=interval(rows,diffs[:,:,4])
    total=round(total,9);low=round(low,9)
    t.update(dims=diffs.mean(0).tolist(),valid=len(valid),wtl=wl.tolist(),changed=total,lower_math=low,
             valid_mean=np.mean(valid,axis=0).tolist() if valid else None,exposures=len(pools)*len(rows))
    return t

def run(out):
    out.mkdir()
    f=BASE/'freeze01'
    assert verify(f)['sources']==files()
    frozen=read(f/'choices.jsonl')
    bound,meta=attach(read(BASE/'pack01/all.jsonl'))
    assert len(frozen)==len(bound)==140
    rows=[]
    for a,b in zip(frozen,bound,strict=True):
        assert all(a[k]==b[k] for k in ('id','qid','j'))
        rows.append(a|b)
    write(out/'receipt.jsonl',bound)
    ans=dict(keys=KEYS,meta=meta,primary={},pools={},head={},totals={})
    methods=['on_ped','dual','math','ped','ungated','loose','on_math','coin','cal']
    for a in methods:
        ans['primary'][a]=study(rows,MAIN,a)
        ans['head'][a]=study(rows,MAIN,'on_ped',a)
    for a in ['parent','on_ped','dual']:
        ans['totals'][a]=study(rows,MAIN,a,None)
    for k in POOLS:
        ans['pools'][k]={a:study(rows,[k],a) for a in ('on_ped','dual','ped','math','cal')}
    ans['reverse']=study(rows,MAIN,'on_ped',side='reverse')
    assert np.allclose(ans['reverse']['dims'],ans['primary']['on_ped']['dims'])
    ans['stable']=dict(Counter(sum(r['use'][k]['choice']['on_ped']!=0 for k in MAIN) for r in rows))
    ans['sources']=dict(Counter(NAMES[r['use'][k]['choice']['on_ped']] for r in rows for k in MAIN))
    vals=[];paired=[]
    for r in rows:
        t=contrast(r,MAIN,'on_ped','parent')
        vals.append(dict(j=r['j'],qid=r['qid'],diff=t[0][:,4].tolist(),changes=t[3],valid=len(t[1]),
                         choices=[r['use'][k]['choice']['on_ped'] for k in MAIN]))
        # Same 6 non-parent positions as the previous all-pairs comparison.
        x=dict(qid=r['qid'],image=r['blind'],flags=r['flags'][1:],scores={})
        from ..dual_read.freeze import NAMES as names
        for k,i in enumerate(range(1,7)):x['scores'][names[k]]=r['scores'][i]
        if not r['blind']:
            x.update(math=r['math'][1:],ped=r['ped'][1:])
        paired.append(x)
    ans['pairs']=paircheck(paired)
    write(out/'students.jsonl',vals)
    write(out/'pair_inputs.jsonl',paired)
    save(out/'results.json',ans)
    save(out/'done.json',dict(inputs=sha(f/'done.json'),code=sha(Path(__file__)),
            receipt=sha(Path(__file__).with_name('receipts.py')),api=0,hashes={f.name:sha(f) for f in out.iterdir()}))
    print(meta['n'],ans['primary']['on_ped']['bounds'],ans['primary']['on_ped']['ci'])
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
