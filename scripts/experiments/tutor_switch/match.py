"""Post-hoc matching, same switch count, not an online deployment policy."""
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import cho_solve,cho_factor
from .fit import extract_all,features,labels,SG,rows,load,dump,digest,write
from .score import bounds,boot

def choose(data,scores,limit=13):
    must=[];opt=[];picks=np.zeros(len(data),dtype=int)
    for i,(x,z) in enumerate(zip(data,scores,strict=True)):
        ok=[j for j in x['eligible'] if x['hash'][j]!=x['hash'][0]]
        if not ok:continue
        j=max(ok,key=lambda j:z[j])
        if 0 not in x['eligible']:must.append(i);picks[i]=j
        else:opt.append((z[j]-z[0],i,j))
    order=sorted(opt,key=lambda x:-x[0])[:limit]
    for _,i,j in order:picks[i]=j
    assert sum(picks>0)==len(must)+limit
    return picks,np.isin(np.arange(len(data)),must)

def run(out):
    out.mkdir();root=out.parent
    enc=extract_all(root/'encode01')
    tr=rows(root/'input01/train.jsonl')
    v,r,_=features(tr,enc)
    rms=load(root/'fit02/train.json')['rms']
    x=.5*(v.reshape(77,3,-1)[:,1:]-v[::3,None]).reshape(154,-1)/rms
    prior=(r.reshape(77,3)[:,1:]-r[::3,None]).ravel()
    y=labels(root)[2]
    C=cho_factor(x@x.T+.25*np.eye(len(y)))
    rng=np.random.default_rng(1216)
    trials=np.array([y]+[rng.permutation(y) for _ in range(1000)]).T
    coef=cho_solve(C,trials-prior[:,None])
    assert np.allclose(x.T@coef[:,0],np.load(root/'fit02/models.npz')['full'])
    results={}
    for pool in ['seven','six']:
        data=rows(root/f'fit02/{pool}.jsonl')
        q=[x['q'] for x in data]
        n=len(data);m=len(data[0]['hash'])
        if pool=='seven':
            val=rows(root/'audit02/cases.jsonl')
            v,r,last=features(rows(root/'input01/dev.jsonl'),enc)
            goodness=np.array([[[a['strict'],a['label']=='P',a['label'][0]=='E',a['ok']] for a in t['drafts']] for t in val],int)
        else:
            val=rows(root/'score02/six.jsonl')
            ext=extract_all(SG/'encode01/dev')
            v,r,last=map(np.array,zip(*(ext[243+i] for i in range(840))))
            def delta(t,k):
                lo,hi=bounds(dict(source={'pick':k,'parent':t['arms'][0]},scores=t['score']),{'pick':1,'parent':-1})
                return [lo[4],hi[4]]
            goodness=np.array([[delta(t,k) for k in t['arms']] for t in val])
        assert [t['i'] for t in val]==[t['i'] for t in data]
        assert np.allclose(r.reshape(n,m),[t['prm'] for t in data])
        ix=np.arange(n);u=.5*(v-np.repeat(v[::m],m,axis=0))/rms
        B=u@x.T
        se=np.sqrt(np.maximum(0.,(u*u).sum(1)-(B*cho_solve(C,B.T).T).sum(1))).reshape(n,m)
        gain=(B@coef).reshape(n,m,-1)+(r-np.repeat(r[::m],m)).reshape(n,m,1)
        for i,t in enumerate(data):
            first=[t['hash'].index(k) for k in t['hash']]
            se[i]=se[i,first];gain[i]=gain[i,first]
        full=np.array([t['gains']['full'] for t in data])
        assert np.allclose(gain[:,:,0],full,rtol=0,atol=1e-12)
        scores=dict(length=-np.array([t['lengths'] for t in data]),prm=r.reshape(n,m),last=last.reshape(n,m),
                    full=full,raw_sd=r.reshape(n,m)-se,full_sd=full-se)
        summary={};plans={};log=[]
        def stats(p):
            picked=goodness[ix,p];d=picked-goodness[:,0]
            if pool=='seven':
                return [*picked.sum(0).tolist(),*np.maximum(d[:,:2],0).sum(0).tolist(),*np.maximum(-d[:,:2],0).sum(0).tolist()]
            return d.mean(0).tolist()
        for name,z in scores.items():
            choices,must=choose(data,z)
            if name=='full_sd':assert choices.tolist()==[t['choice']['cautious_full'] for t in data]
            plans[name]=choices
            summary[name]=dict(total=stats(choices),forced_only=stats(np.where(must,choices,0)),optional_only=stats(np.where(must,0,choices)))
        for name,choices in plans.items():
            d=goodness[ix,plans['full_sd']]-goodness[ix,choices]
            if pool=='six':
                dif=[]
                for t,j,k in zip(val,plans['full_sd'],choices):
                    lo,hi=bounds(dict(source={'a':t['arms'][j],'b':t['arms'][k]},scores=t['score']),{'a':1,'b':-1})
                    dif.append([lo[4],hi[4]])
                d=np.array(dif)
            summary[name]['paired_full_sd_minus_this']=[boot(q,col) for col in d.T[:2]]
        for i,t in enumerate(data):
            log.append(dict(i=t['i'],q=t['q'],forced=bool(must[i]),se=se[i].tolist(),scores={k:z[i].tolist() for k,z in scores.items()},
                    choices={k:int(z[i]) for k,z in plans.items()},values=goodness[i].tolist()))
        write(out/f'{pool}.jsonl',log)
        shuffled=np.array([stats(choose(data,gain[:,:,i]-se)[0]) for i in range(1,1001)])
        np.save(out/f'{pool}.npy',shuffled)
        ref=summary['full_sd']['total']
        results[pool]=dict(methods=summary,forced=int(sum(must)),voluntary=13,shuffle_average=shuffled.mean(0).tolist(),
            at_least_as_high=np.mean(shuffled>=ref,axis=0).tolist(),cols=['joint','math','err','cite','joint_up','math_up','joint_down','math_down'] if pool=='seven' else ['delta_lo','delta_hi'])
        for k,a in summary.items():print(pool,k,np.round(a['total'],5),np.round(a['forced_only'],5))
        print('shuffle',shuffled.mean(0),results[pool]['at_least_as_high'])
    dump(out/'done.json',dict(entry=digest(Path(__file__)),plan=digest(root/'保守核验约定.md'),results=results,hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
