"""Diagnosis-only offline comparison, clustered by current question."""
from .predict import BASE,Path,root,src,sys,check,data,lines,dump
from ..harness.experiment import summary
import numpy as np
from collections import Counter
T='Transfer Deficit'
P='Procedural Error'
def analyze(rows):
    out={}
    classes=['Conceptual Gap',P,'Recall Failure',T]
    q=[z['q'] for z in rows]
    keys,ix=np.unique(q,return_inverse=True)
    k=len(keys)
    samples=np.random.default_rng(1217).integers(k,size=(20000,k))
    sims={}
    for arm in ('base','fixed','selected','released','writer'):
        Y=[z['gold'] for z in rows]
        pred=[z[arm] for z in rows]
        mat=np.zeros((k,4,4),int)
        for i,(a,b) in enumerate(zip(Y,pred,strict=True)):mat[ix[i],classes.index(a),classes.index(b)]+=1
        stats=summary(Y,pred)
        total=mat.sum(0)
        assert stats['missing']==0 and np.trace(total)==stats['correct']
        recall=np.diag(total)/total.sum(1)
        assert np.isclose(stats['macro_f1'],(2*np.diag(total)/(total.sum(0)+total.sum(1))).mean())
        ts=np.zeros((len(samples),k),int)
        np.add.at(ts,(np.arange(len(samples))[:,None],samples),1)
        W=(ts@mat.reshape(k,16)).reshape(-1,4,4)
        tp=np.diagonal(W,axis1=1,axis2=2)
        sims[arm]=np.c_[tp.sum(1)/W.sum((1,2)),(2*tp/np.maximum(W.sum(1)+W.sum(2),1)).mean(1)]
        out[arm]=dict(stats=stats,order=classes,matrix=total.tolist(),recall=recall.tolist(),support=total.sum(1).tolist(),
                      cross=int(total[1,3]+total[3,1]))
    def contrast(a,b):
        correct=lambda r,key:int(r['gold']==r[key])
        v=Counter(correct(r,a)-correct(r,b) for r in rows)
        return dict(n=len(rows),questions=k,win=v[1],loss=v[-1],changed=sum(z[a]!=z[b] for z in rows),
                    interval=np.quantile(sims[a]-sims[b],[.025,.975],axis=0).tolist())
    out['pairs']={a+'-'+b:contrast(a,b) for a,b in [('selected','base'),('fixed','base'),('selected','released')]}
    return out
def run(out,folder):
    u=BASE/folder
    assert check(u)['source']==data.digest(BASE/'fit01/done.json')
    check(BASE/'fit01')
    rows=data.read_jsonl(u/'public_predictions.jsonl')
    other=root/'harness_release_20261216_r2/public.jsonl'
    release=data.read_jsonl(other)
    for r,x in zip(rows,release,strict=True):
        assert r['id']==x['id'] and r['base']==x['prefix_candidate']
        r.update(released=x['prediction'],writer=x['baseline'])
    out.mkdir()
    lines(out/'before.jsonl',rows)
    gold=[dict(sample_id=z['sample_id'],target=data.assistant_target(z)) for z in data.read_jsonl(src/'stage2.jsonl')]
    gold+=data.read_jsonl(src/data.DEV_REFERENCES)
    for r,t in zip(rows,gold,strict=True):
        assert r['id']==t['sample_id']
        r.update(gold=t['target']['diagnosis'])
    lines(out/'paired.jsonl',rows)
    results={'stage':analyze(rows[:140]),'dev':analyze(rows[140:])}
    dump(out/'results.json',results)
    dump(out/'done.json',dict(archive=data.digest(other),source=data.digest(u/'done.json'),api=0,
        code=data.digest(Path(__file__)),hashes={f.name:data.digest(f) for f in out.iterdir()}))
    for k,s in results.items():
        print(k,{a:(v['stats']['correct'],round(v['stats']['macro_f1'],5),v['matrix'][3][3],v['cross']) for a,v in s.items() if a!='pairs'})
        print(s['pairs']['selected-base'])
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
