"""Train two independent classifiers, snapshot, then compare. CPU only."""
import sys,re,shutil,traceback,json
from contextlib import redirect_stdout
from pathlib import Path
from collections import Counter
import joblib
from threadpoolctl import threadpool_limits
import numpy as np
from .exact_forest import classifier,PROFILES,candidates,display,pick
from .live import fields
from .live_data import B,PANEL,FOLD
from .live_gpu import read,rows,dump,sha
from .aligned_rank import SOURCE, OUT
from .cardpool import lines

HERE=B/'exact_harness_20261222_r1'
V2=B/'minimal420_20261222_r1/freeze03/audit.jsonl'
MODEL=Path(__file__).with_name('exact_forest.py')

def explicit(label,r):
    assert r['id']==label['id']
    gold=set(label['gold'])|set(re.findall(r'题[（(](\d+)[）)]',label['text']))
    assert gold<={t['q'] for t in r['pool']}
    return gold

def identities(r,ps,profile):
    return [fields(r['h'][i-1])['qid'] if profile=='original' else r['h'][i-1] for i in ps]

def stats(gold,selected):
    s=Counter(n=len(selected),exact=0,nonempty_exact=0,empty_exact=0,missing_only=0,extra_only=0,both=0)
    for g,p in zip(gold,selected,strict=True):
        p=set(p)
        s.update(labelled=int(bool(g)),needed=len(g),shown=len(p),correct=len(p&g),
            exact=int(p==g),nonempty_exact=int(bool(g) and g==p),empty_exact=int(not g and not p),
            missing_only=int(p<g),extra_only=int(g<p),both=int(bool(g-p) and bool(p-g)))
    return dict(s)

def run(out):
    pool=SOURCE/'pool01/features.joblib'
    train=SOURCE/'align03/train.jsonl'
    inputs=[pool,train,V2,FOLD,PANEL,MODEL,Path(__file__),OUT/'build01/train_public.jsonl',OUT/'build01/dev.jsonl']
    dump(out/'config.json',dict(files={str(p):sha(p) for p in inputs},api=0,gpu=0,
      model=classifier().get_params(),selection='five-fold exact, break ties by nonempty exact then prefer defaults'))
    assert sha(pool)==read(SOURCE/'pool01/status.json')['pool']
    data=joblib.load(pool)
    ids=[r['id'] for r in data]
    assert len(ids)==len(set(x.split('||')[0] for x in ids))==560
    folds=read(FOLD)
    assert ids[:420]==folds['ids']
    panel=set(read(PANEL)['fit'])
    pilot=[j for j,k in enumerate(ids[:420]) if k in panel]
    assert len(pilot)==len(panel)==128
    qs=[fields(r['now'])['qid'] for r in data]
    assert not set(qs[:420])&set(qs[420:])
    dump(out/'ids.json',dict(train=ids[:420],pilot=pilot,dev=ids[420:],folds=folds['folds']))
    baseline=rows(inputs[-2])+rows(inputs[-1])
    assert [t['id'] for t in baseline]==ids
    revised={x['id']:{a['record'] for a in x['selected']} for x in rows(V2)}
    gt=dict(original=[explicit(t,r) for t,r in zip(rows(train),data[:420],strict=True)],
            revised=[revised[k] for k in ids[:420]])
    assert [sum(map(len,gt[p])) for p in PROFILES]==[393,361]
    folder=out/'bundle'
    shutil.copytree(OUT/'release01/adaptive',folder/'public')
    cuts={};report={}
    for profile in PROFILES:
        gold=gt[profile]
        print('Features',profile,flush=True)
        pairs=[candidates(r,profile) for r in data]
        keys=[identities(r,ps,profile) for r,(ps,x) in zip(data,pairs,strict=True)]
        y=[np.array([int(k in g) for k in items]) for items,g in zip(keys[:420],gold,strict=True)]
        assert sum(t.sum() for t in y)==sum(map(len,gold))
        def learn(ix):
            use=[i for i in ix if pairs[i][0]]
            x=np.concatenate([pairs[i][1] for i in use])
            labels=np.concatenate([y[i] for i in use])
            return classifier().fit(x,labels)
        def score(m,ix):
            idx=[i for i in ix if pairs[i][0]]
            ps=m.predict_proba(np.concatenate([pairs[i][1] for i in idx]))[:,1]
            z=0; d={}
            for i in ix:
                n=len(keys[i])
                d[i]=ps[z:z+n].tolist();z+=n
            assert z==len(ps)
            return d
        scores={}
        for j,f in enumerate(folds['folds']):
            a,b=f['fit'],f['held']
            assert sorted(a+b)==list(range(420)) and not {qs[i] for i in a}&{qs[i] for i in b}
            m=learn(a)
            joblib.dump(m,out/f'{profile}_fold{j}.joblib',compress=2)
            scores.update(score(m,b))
            print('Held',j,len(b),flush=True)
        assert sorted(scores)==list(range(420))
        def idx(i,probs,cut):return pick(probs[i],**cut)
        def vals(ix,probs,cut):return [[keys[i][k] for k in idx(i,probs,cut)] for i in ix]
        grid=[]
        for minimum in (.5,.4,.6,.3):
            for first in (.5,.4,.3,.2,.1,0.):
                if first>minimum: continue
                cut=dict(minimum=minimum,first=first)
                grid.append(dict(cut=cut,metrics=stats(gold,vals(range(420),scores,cut))))
        best=max(grid,key=lambda v:(v['metrics']['exact'],v['metrics']['nonempty_exact']))
        cut=cuts[profile]=best['cut']
        dump(out/f'{profile}_grid.json',grid)
        m=learn(range(420))
        joblib.dump(m,folder/f'{profile}.joblib',compress=2)
        allscores=score(m,range(560))
        rep=report[profile]=dict(cut=cut,fixed_oof=grid[0]['metrics'],selected_oof=best['metrics'],
                pilot=stats([gold[i] for i in pilot],vals(pilot,scores,cut)),
                fitted=stats(gold,vals(range(420),allscores,cut)))
        print(profile,rep,flush=True)
        for name,ix,probs in [('train_oof',range(420),scores),('train_fit',range(420),allscores),('dev',range(420,560),allscores)]:
            pub=[]
            for i in ix:
                ps=[pairs[i][0][j] for j in idx(i,probs,cut)]
                t=display(data[i],ps,baseline[i]['prediction'],profile)
                pub.append(t)
            lines(out/f'{profile}_{name}.jsonl',pub)
            lines(out/f'{profile}_{name}_scores.jsonl',[dict(id=ids[i],positions=pairs[i][0],scores=probs[i]) for i in ix])
    dump(folder/'manifest.json',dict(code=sha(MODEL),files={p.relative_to(folder).as_posix():sha(p)
            for p in folder.rglob('*') if p.is_file()},cuts=cuts))
    dump(out/'frozen.json',{p.name:sha(p) for p in out.glob('*.jsonl')})
    print('predictions fixed',flush=True)
    tv=SOURCE/'align03/dev.jsonl'
    dev=[explicit(t,r) for t,r in zip(rows(tv),data[420:],strict=True)]
    assert sum(map(len,dev))==132
    report['original']['dev']=stats(dev,[x['chosen'] for x in rows(out/'original_dev.jsonl')])
    report['original']['dev_labels']=sha(tv)
    dump(out/'summary.json',report)
    print(report['original']['dev'])

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    out=HERE/sys.argv[1]
    out.mkdir(parents=True)
    with (out/'run.log').open('x',encoding='utf8') as f,redirect_stdout(f),threadpool_limits(1):
        try:run(out)
        except BaseException:
            traceback.print_exc(file=f);dump(out/'status.json',dict(ok=False));raise
        dump(out/'status.json',dict(ok=True))
