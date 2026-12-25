"""Nested threshold validation and a direct event-set classifier on revised V2 only."""
import sys,traceback
from contextlib import redirect_stdout
import numpy as np
import joblib
from threadpoolctl import threadpool_limits
from .exact_fit import HERE,V2,stats,SOURCE,Path,rows,read,lines,sha,dump
from .exact_forest import classifier,candidates,pick,display
from .exact_revised import public_candidates

def setrow(r):
    ps,x=public_candidates(r)
    # Shape encodes which anchor roles can be selected, not which IDs they have.
    feats=[len(ps)]
    for j in range(4):
        if j<len(ps):
            feats.extend(x[j])
        else:
            feats.extend([-1]*x.shape[1])
    return ps,feats

def run(out,forest):
    inputs=[Path(__file__),Path(__file__).with_name('exact_revised.py'),V2,SOURCE/'pool01/features.joblib',forest/'ids.json',forest/'revised_grid.json']
    dump(out/'config.json',dict(cpu=1,gpu=0,api=0,files={str(p):sha(p) for p in inputs}))
    rows0=joblib.load(inputs[3])[:420]
    manifest=read(inputs[4]);dump(out/'manifest.json',manifest)
    assert manifest['train']==[r['id'] for r in rows0]
    groups=[set(f['held']) for f in manifest['folds']]
    grid=[v['cut'] for v in read(inputs[5])]
    gold0={r['id']:{a['record'] for a in r['selected']} for r in rows(V2)}
    gold=[gold0[r['id']] for r in rows0]
    ref=rows(forest/'revised_train_oof.jsonl')
    scores=rows(forest/'revised_train_oof_scores.jsonl')
    ps,x=zip(*(candidates(r,'revised') for r in rows0))
    ys=[np.array([int(r['h'][p-1] in g) for p in positions]) for r,positions,g in zip(rows0,ps,gold)]
    qs,arr=zip(*(setrow(r) for r in rows0))
    arr=np.asarray(arr)
    mask=np.array([sum(1<<j for j,p in enumerate(pp) if r['h'][p-1] in g) for pp,r,g in zip(qs,rows0,gold)])
    def event(i,pp):return {rows0[i]['h'][p-1] for p in pp}
    def choose(i,s,c):return [ps[i][j] for j in pick(s,**c)]
    assert all(scores[i]['positions']==ps[i] and scores[i]['id']==r['id']==ref[i]['id'] for i,r in enumerate(rows0))
    cache={};results=[{},{}];idx=set(range(420));cuts=[]
    for k,outer in enumerate(groups):
        tr=sorted(idx-outer);te=sorted(outer)
        m=classifier().fit(arr[tr],mask[tr])
        for i,code in zip(te,m.predict(arr[te])):
            results[1][i]=[p for j,p in enumerate(qs[i]) if code&(1<<j)]
        for j,inner in enumerate(groups):
            if j<=k:continue
            use=sorted(i for i in idx-outer-inner if ps[i])
            m=classifier().fit(np.concatenate([x[i] for i in use]),np.concatenate([ys[i] for i in use]))
            test=sorted(outer|inner)
            prob=m.predict_proba(np.concatenate([x[i] for i in test if ps[i]]))[:,1]
            z=0
            for i in test:
                cache[(k if i in inner else j,i)]=prob[z:z+len(ps[i])].tolist()
                z+=len(ps[i])
            assert z==len(prob)
        def criterion(c):
            exact=[i for i in tr if gold[i]==event(i,choose(i,cache[k,i],c))]
            return len(exact),sum(bool(gold[i]) for i in exact)
        cut=max(grid,key=criterion)
        cuts.append(cut);print(k,cut,flush=True)
        for i in te:results[0][i]=choose(i,scores[i]['scores'],cut)
    dump(out/'inner_scores.json',[dict(outer=k,i=i,score=s) for (k,i),s in cache.items()])
    summary=dict(cuts=cuts)
    for name,result in zip(['nested','direct'],results):
        public=[display(r,result[i],ref[i]['prediction'],'revised') for i,r in enumerate(rows0)]
        lines(out/f'{name}.jsonl',public)
        summary[name]={}
        for label,ix in [('full',sorted(idx)),('pilot',manifest['pilot']),('pairs',[i for i,g in enumerate(gold) if len(g)==2])]:
            summary[name][label]=stats([gold[i] for i in ix],[event(i,result[i]) for i in ix])
    dump(out/'summary.json',summary)
    print(summary)

if __name__=='__main__':
    out=HERE/sys.argv[1]
    out.mkdir()
    with (out/'run.log').open('x',encoding='utf8') as f,redirect_stdout(f),threadpool_limits(1):
        try:run(out,HERE/sys.argv[2])
        except BaseException:
            traceback.print_exc(file=f);dump(out/'status.json',dict(ok=False));raise
        dump(out/'status.json',dict(ok=True))
