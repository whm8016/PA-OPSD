"""Fixed 128 exploration for display policy and full train-only 420 grouped cross-fitting."""
from pathlib import Path
import sys,joblib
import numpy as np
from threadpoolctl import threadpool_limits
from .live import packet,NAMES
from .live_fit import train
from .live_data import FOLD,SRC
from .live_gpu import ROOT,read,rows,dump,sha
from .cardpool import lines
from .official_policy import ranking,select,predict
from ..study_cards.harness.learn import mentioned

def fit(out,n):
    path=out.parent/'pool01'
    assert read(path/'status.json')['pool']==sha(path/'features.joblib')
    data=joblib.load(path/'features.joblib')
    ids=read(ROOT/'pool01/manifest.json')
    assert [r['id'] for r in data]==ids['train']+ids['dev']
    folds=read(FOLD)
    assert folds['ids']==ids['train']
    tr=rows(SRC/'sft_memory_first.jsonl')
    assert [r['sample_id'] for r in tr]==ids['train']
    labels=[packet.data.assistant_target(r) for r in tr]
    indices=[i for i in range(420) if n==420 or data[i]['id'] in ids['pilot']]
    assert n in (128,420) and len(indices)==n
    cfg=dict(n=n,api=0,seed=42,folds=folds['folds'],fit=indices,source=sha(Path(__file__)),
             features=NAMES,pool=sha(path/'features.joblib'),train=sha(SRC/'sft_memory_first.jsonl'))
    dump(out/'config.json',cfg)
    X=np.array([r['v'] for r in data[:420]],dtype=object)
    y=np.array([r['diagnosis'] for r in labels])
    z=np.array([packet.router.numeric(v) for v in X])
    output={}
    for j,f in enumerate([dict(fit=indices,held=list(range(420,560))),*folds['folds']]):
        fit=[i for i in f['fit'] if i in indices]
        held=[i for i in f['held'] if i in indices or j==0]
        assert not set(fit)&set(held) and set(fit)<=set(indices)
        rank=train([data[i] for i in fit],[labels[i] for i in fit],[])
        dump(out/f'rank{j}.json',rank)
        model=(packet.router.qp.fit(X,y,np.array(fit),0,0),packet.router.fit_tree(z[fit],y[fit],2,16),
               dict(confidence=.9,mode='recall_concept'))
        joblib.dump(model,out/f'diag{j}.joblib')
        for i in held:
            assert i not in output
            output[i]=(j,rank['weights'],model)
        print(j,len(fit),rank['supervised'],flush=True)
    assert len(output)==n+140
    if n==128:
        # Maximize pooled F1 with a small recall preference (F1.15). No dev labels.
        oof={i:ranking(data[i],output[i][1]) for i in indices}
        grid=[]
        for threshold in [0,.05,.10,.15,.20,.25,.3,.4,1.]:
            a=b=c=0
            for i in indices:
                g=mentioned(labels[i]['content'])&{t['q'] for t in data[i]['pool']}
                if not g:continue
                shown={x['q'] for x in select(oof[i],threshold)}
                a+=len(shown&g);b+=len(g);c+=len(shown)
            beta2=1.15**2
            grid.append(dict(threshold=threshold,hit=a,gold=b,shown=c,utility=(1+beta2)*a/(beta2*b+c)))
        dump(out/'grid.json',grid)
        threshold=max(grid,key=lambda x:(x['utility'],x['threshold']))['threshold']
    else:threshold=read(out.parent/'fit128/status.json')['threshold']
    for split,ii in [('train',indices),('dev',range(420,560))]:
        lines(out/(split+'.jsonl'),[dict(i=i,fold=output[i][0],**predict(data[i],*output[i][1:],threshold)) for i in ii])
    dump(out/'status.json',dict(n=n,dev=140,threshold=threshold,train=sha(out/'train.jsonl'),blind=sha(out/'dev.jsonl')))
    print(threshold,flush=True)
if __name__=='__main__':
    with threadpool_limits(1):fit(Path(sys.argv[1]),int(sys.argv[2]))
