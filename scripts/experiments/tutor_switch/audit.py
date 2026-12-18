"""Independently replay decisions in primal space. Verify matched denominators and label access."""
from pathlib import Path
import sys
import numpy as np
from .fit import rows,load,dump,write,digest,SEEDS,ACQ,extract_all,features,labels,LABEL,V,quality
from .score import A

def run(out):
    out.mkdir()
    root=out.parent
    models=root/'fit02';source=root/'input01'
    tr=rows(source/'train.jsonl');dev=rows(source/'dev.jsonl')
    assert not {r['stem'] for r in tr}&{r['stem'] for r in dev}
    assert len({r['id'] for r in tr})==77 and len({r['id'] for r in dev})==86
    b,m,y=labels(root)
    enc=extract_all(root/'encode01')
    v,r,_=features(tr,enc)
    x=np.vstack([v[i]-v[i-i%3] for i in range(len(v)) if i%3])
    x=x/(2*np.sqrt(np.square(x).sum()/len(x)))
    prior=np.array([r[i]-r[i-i%3] for i in range(len(r)) if i%3])
    wr=np.load(models/'models.npz')
    fits=rows(models/'fits.jsonl')
    error=[];all_events={};new=[]
    for e in fits:
        key=e['key'];idx=e['selected']
        if key!='full':assert len({i//2 for i in idx})==12*e['round']==len(idx)
        assert np.array_equal(y[idx],e['targets'])
        coef=wr[key]
        grad=x[idx].T@(x[idx]@coef+prior[idx]-y[idx])+.25*coef
        error.append(float(np.linalg.norm(grad)))
        assert error[-1]<1e-8 and abs(e['check']['finite']-e['check']['gradient'])<1e-6
        all_events[key]=e
    for seed in SEEDS:
        event=lambda a,k:all_events[f'{a}_{seed}_{k}']
        for name in ACQ:
            assert event(name,1)['selected']==event('adaptive',1)['selected']
        for j in (1,2):
            for k in ['frozen','geometry']:
                assert event('adaptive',j)['selected']==event(k,j)['selected']
        assert event('frozen',3)['priority']==event('frozen',2)['priority']
        sets=[set(event(k,3)['new']) for k in ('adaptive','frozen')]
        new.append(dict(seed=seed,changed=len(sets[0]-sets[1]),people_changed=len({i//2 for i in sets[0]}-{i//2 for i in sets[1]})))
    panel=rows(A/'pool01/panel.jsonl')
    decisions=rows(models/'seven.jsonl')
    report=load(root/'score02/metrics.json')
    details=[]
    for t,old in zip(decisions,panel,strict=True):
        data=[z for z in dev if z['i']==t['i']]
        i=t['i'];assert i==old['i']
        g,p,_=features(data,enc)
        scale=load(models/'train.json')['rms']
        delta=(g-g[0])*.5/scale
        records=[]
        for j,d in enumerate(data):
            o=old['candidates'][d['arm']]
            assert o['text']==d['text'] and t['flags'][j]==quality(d['public'],d['text'])
            records.append(dict(arm=d['arm'],label=o['tag'],why=o['why'],ok=t['flags'][j]['ok'],outside=t['flags'][j]['outside'],
                strict=int(o['tag']=='P' and t['flags'][j]['ok']),text=d['text']))
        choices={}
        for seed in SEEDS:
            key='adaptive_'+str(seed)+'_3'
            vec=delta@wr[key]+p-p[0]
            assert np.allclose(vec,t['gains'][key],atol=1e-12)
            allowed=t['eligible'] or [0]
            used=t['choice'][key]
            assert abs(vec[used]-max(vec[allowed]))<1e-12
            assert used==allowed[int(np.argmax(np.array(t['gains'][key])[allowed]))]
            assert used==t['hash'].index(t['hash'][used])
            choices[str(seed)]=dict(arm=t['arms'][t['choice'][key]],values=vec.tolist())
        details.append(dict(i=i,q=t['q'],public=data[0]['public'],drafts=records,models=choices,chosen=t['choice']))
    for mode in ('adaptive','frozen','random','variance','reverse','short_train','geometry'):
        totals=[]
        for seed in SEEDS:
            val=sum(z['drafts'][z['chosen'][f'{mode}_{seed}_3']]['strict'] for z in details)
            totals.append(val)
        assert np.isclose(np.mean(totals),report['summary'][mode+'_3']['strict'])
    raw=rows(root/'score02/six.jsonl')
    assert len(raw)==140 and sum(t is None for z in raw for t in z['score'].values())==11
    write(out/'cases.jsonl',details)
    conf=load(root/'encode01/done.json')
    proof=dict(train_questions=len(set(t['stem'] for t in tr)),shared=0,fits=len(fits),max_grad=max(error),changes=new,
        unique=conf['n'],computed=conf['forwards'],records=len(details),calls=0,sealed=0,weights=digest(models/'models.npz'),
        hashes={str(f):digest(f) for f in [Path(__file__),root/'score02/metrics.json',out/'cases.jsonl',LABEL]})
    dump(out/'verified.json',proof)
    print(proof)
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
