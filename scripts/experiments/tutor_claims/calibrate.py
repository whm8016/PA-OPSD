"""Strong diagnostic controls, confined to an independent set of real current questions."""
import numpy as np
from pathlib import Path
from .profiles import one
from ..tutor_repair.task import read,rows,write,add
import sys

def choose(s,y):
    if s.size==0:return 0.
    distinct=np.unique(s)
    candidates=np.unique(np.r_[0.,distinct[0]-1,(distinct[:-1]+distinct[1:])/2,distinct[-1]+1])
    ok=((s[None,:,:]-candidates[:,None,None])*y[None,:,:]>0)
    return float(candidates[np.lexsort((candidates,abs(candidates),-ok.all(2).sum(1),-ok.sum((1,2))))[0]])

def test(s,y,m,thresholds):
    signed=y*(s-thresholds[:,None])
    count=np.sum(signed>0,axis=1)
    return dict(n=len(s),both=int(sum(count==8)),individual=int(sum(count)),cells=int(s.size),
        predict_right=int((s>thresholds[:,None]).sum()),questions=len({r['cur'] for r in m}),
        equal_question=float(np.mean([np.mean([c==8 for c,x in zip(count,m) if x['cur']==k]) for k in sorted({r['cur'] for r in m})])))

def crossfit(s,y,m):
    th=np.zeros(len(m));info={}
    for cur in sorted({r['cur'] for r in m}):
        old={v for x in m if x['cur']==cur for v in x['old']}
        held=np.array([x['cur']==cur for x in m])
        train=np.array([x['cur']!=cur and not old.intersection(x['old']) for x in m])
        assert not ({v for x,ok in zip(m,held) if ok for v in x['ids']}&{v for x,ok in zip(m,train) if ok for v in x['ids']})
        th[held]=v=choose(s[train],y[train])
        info[cur]=dict(training=int(train.sum()),test=int(held.sum()),threshold=v)
    return th,info

def run(o,stage,out):
    out.mkdir()
    v=read(o/stage/'verified.json')
    assert v['ok']
    cpu=stage.startswith('cpu_full')
    src=o/stage/'result'
    names=['start','live','fixed'] if cpu else ['confirm']
    meta=read(o/'cross01/metadata.json')['admit']
    summary={}
    for arm in names:
        x,t=[rows(src/(arm+str(i)+'.jsonl')) for i in (0,1)]
        assert len(x)==len(t)==len(meta)==73
        assert all(b['rank']==a['key']==r['key'] and a['signs']==r['signs'] for a,r,b in zip(x,t,meta))
        for scale in ['mean','total']:
            y=np.array([r['signs']*2 for r in x])
            s=np.array([one(a,scale)['cell']+one(b,scale)['cell'] for a,b in zip(x,t)])*y
            thresholds,info=crossfit(s,y,meta)
            plain=test(s,y,meta,np.zeros(len(s)))
            learned=test(s,y,meta,thresholds)
            both=(((s-thresholds[:,None])*y)>0).all(1)
            raw=(y*s>0).all(1)
            # Compare one person's two exercises, then the same exercise across people.
            rel=(s*y).reshape(len(s),2,2,2)
            person=(rel.sum(3)>0).all((1,2))
            exercise=(rel.sum(2)>0).all((1,2))
            joint=(rel.sum((2,3))>0).all(1)
            for i,r in enumerate(meta):
                add(out/(arm+'_'+scale+'.jsonl'),dict(key=r['rank'],qid=r['cur'],raw=s[i].tolist(),truth=y[i].tolist(),
                    threshold=float(thresholds[i]),pass_raw=bool(raw[i]),pass_adj=bool(both[i]),per_person=bool(person[i]),
                    per_exercise=bool(exercise[i]),joint=bool(joint[i])))
            tag=arm+'_'+scale
            summary[tag]=dict(raw=plain,calibrated=learned,folds=info,fit_all=choose(s,y),
                per_person=int(person.sum()),per_exercise=int(exercise.sum()),joint=int(joint.sum()),
                rescued=int((~raw&both).sum()),lost=int((raw&~both).sum()))
            print(tag,plain['both'],learned['both'],learned['individual'],int(person.sum()),int(exercise.sum()),int(joint.sum()))
    write(out/'summary.json',summary)

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
