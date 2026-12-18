"""Paired per-student results with question cluster resampling."""
import sys,json
from pathlib import Path
import numpy as np
from ..tutor_handoff.pack import digest,load,rows,dump,write

def metric(d,m):
    a,b,c=m['mean']
    orig,fix,word=[y[0] for y in d['edits']]
    unique=fix not in (orig,word)
    return dict(gap=b-c,vs_word=int(b>c)+.5*int(b==c),vs_orig=int(b>a)+.5*int(b==a),both=int(b>max(a,c)),fix_ll=b,
                first=int(m['top']==fix),repeat=int(m['top']==orig),unique=unique,near=abs(len(d['edits'][1])-len(d['edits'][2]))<=5)

def run(src,out):
    out.mkdir()
    root=src.parent
    lock=load(src/'done.json')
    assert not lock['short'] and all(digest(src/f)==h for f,h in lock['files'].items())
    dev=rows(root/'input01/dev.jsonl')
    tr=rows(root/'input01/train.jsonl')
    keys=['vs_word','vs_orig','both','fix_ll','first','repeat','gap']
    vocab={y for t in tr for edit in t['edits'] for y in edit}
    groups={}; records=[]; train={}; changes={}
    for seed in [1216,42,314,2718,2026]:
        fit={arm:load(src/f'{seed}_{arm}.json') for arm in ['ce','original','wording','both','fixed','live']}
        one,other=[fit[k]['epochs'][0] for k in ['live','fixed']]
        assert one['changed']==0 and other['changed'] is None
        assert one==dict(other,changed=0) and fit['live']['steps'][:11]==fit['fixed']['steps'][:11]
        changes[seed]=[e['changed'] for e in fit['live']['epochs']]
        for name,x in fit.items():
            assert len(x['steps'])==33 and all([s['ids'] for s in x['steps']]==[s['ids'] for s in z['steps']] for z in fit.values())
            for epoch in [1,2,3]:
                assert sorted(j for s in x['steps'] if s['epoch']==epoch for j in s['ids'])==list(range(43))
        for split,inputs in [('dev',dev),('train',tr)]:
            base=fit['ce']['dev0' if split=='dev' else 'init']
            for name,obj in [('base',base)]+[(k,v['epochs'][-1][split]) for k,v in fit.items()]:
                tab=[]
                for i,x in enumerate(inputs):
                    r=metric(x,{k:v[i] for k,v in obj.items()});tab.append(r)
                    if split=='dev':
                        records.append(dict(j=x['j'],q=x['q'],arm=name,seed=seed,eligible=x['edits'][1][0] in vocab,**r))
                if split=='train':
                    train.setdefault(name,[]).append({k:sum(r[k] for r in tab) for k in keys})
                else:groups.setdefault(name,[]).append(tab)
    write(out/'individual.jsonl',records)
    q=np.array([r['q'] for r in dev])
    sub={'all':np.ones(len(dev),bool),'unique':np.array([r['unique'] for r in groups['base'][0]]),
            'near':np.array([r['near'] for r in groups['base'][0]]),'editable':np.array([r['edits'][1][0] in vocab for r in dev])}
    result={}
    for label,sel in sub.items():
        vocabq,inv=np.unique(q[sel],return_inverse=True)
        draws=np.random.default_rng(1216).integers(len(vocabq),size=(10000,len(vocabq)))
        def ci(v):
            w=np.bincount(inv,weights=v)[draws].sum(1)/np.bincount(inv)[draws].sum(1)
            return dict(mean=float(v.mean()),ci=np.quantile(w,[.025,.975]).tolist(),gain=int((v>0).sum()),loss=int((v<0).sum()))
        r=result[label]=dict(n=int(sel.sum()),q=len(vocabq),methods={},paired={})
        values={m:{k:np.array([[row[k] for row in rep] for rep in runs])[:,sel] for k in keys} for m,runs in groups.items()}
        for m,vs in values.items():
            r['methods'][m]={k:dict(main=ci(v[0]),sums=v.sum(1).tolist(),over_seeds=float(v.mean())) for k,v in vs.items()}
        for m in values:
            if m!='live':
                r['paired'][m]={}
                for k in keys:
                    z=values['live'][k]-values[m][k]
                    r['paired'][m][k]=dict(main=ci(z[0]),five=ci(z.mean(0)))
        if label=='all':
            for m,t in r['methods'].items():print(m,*[t[k]['sums'] for k in ['vs_word','vs_orig','first']])
    dump(out/'results.json',dict(results=result,train=train,changed=changes,fit=digest(src/'done.json'),entry=digest(Path(__file__))))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
