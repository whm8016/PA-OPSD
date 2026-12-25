"""Replay public records plus decoy labels and compare to the frozen choices."""
import json, sys, traceback
from collections import Counter
from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .exact_original import (ROOT,SOURCE,SLOT,FOLD,fields,read,rows,sha,dump,lines,terms,
                             Harness,validate,K,metrics)
from .live_gpu import ROOT as LIVE


def test(out,fit):
    raw=LIVE/'pool01/public.jsonl'
    public=rows(raw)
    manifest=read(fit/'manifest.json')
    sets=read(fit/'frozen.json')
    assert [a['sample_id'] for a in public]==manifest['train']+manifest['dev']
    dump(out/'config.json',dict(api=0,gpu=0,seed=0,inputs={str(p):sha(p) for p in (
         Path(__file__),fit/'frozen.json',raw,FOLD)}))
    dump(out/'manifest.json',manifest)
    for size in range(1,10):
        v=np.random.default_rng(size).random(size)
        p=terms(v[None,:])[1][0]
        for k in range(1,K+1):
            assert np.isclose(p[k-1],sum(np.prod(c) for c in combinations(v,k)))
    print('Direct enumeration validated',flush=True)
    harness=Harness(fit)
    folds=[dict(held=list(range(420,560))),*read(FOLD)['folds']]
    choices=rows(fit/'train.jsonl')+rows(fit/'dev.jsonl')
    replay={}
    variant,rule=sets['selection']['explicit'].split('/')
    for j,f in enumerate(folds):
        if j:
            harness.model=read(fit/f'models{j}.json')[variant]
            harness.base.model=joblib.load(SOURCE/f'fit420/diag{j}.joblib')
        for i in f['held']:
            a=public[i]
            r=validate(a)
            made=harness.predict(dict(r,answer='ANSWER_CANARY',gold=['ANSWER_CANARY'],teacher='TEACHER_CANARY'))
            b=choices[i]
            assert i not in replay and made['id']==b['id'] and b['fold']==j
            assert 'CANARY' not in json.dumps(made)
            for key,val in b['choices'][variant+'/'+rule].items():
                assert val==made[key],(i,key,val,made[key])
            c=json.loads(made['public'][1]['content'].split('学情记录\n')[1].splitlines()[0])
            assert c[SLOT]==[r['history_info'][m-1] for m in made['positions']]
            assert [fields(t)['qid'] for t in c[SLOT]]==made['chosen']
            assert fields(r['question_info'])['qid'] not in made['chosen']
            replay[i]=made
        print('replayed',j,len(replay),flush=True)
    assert len(replay)==560
    summary={}
    for split,idx in [('train',range(420)),('dev',range(420,560))]:
        lines(out/(split+'_public.jsonl'),[replay[i] for i in idx])
        actual=rows(fit/(split+'_scored.jsonl'))
        before=rows(SOURCE/f'release02/{split}_compact.jsonl')
        counts=Counter()
        changes=[]
        for a,b,i in zip(actual,before,idx,strict=True):
            assert b['id']==a['id']==replay[i]['id']
            if not a['gold']:continue
            gold=set(a['gold'])
            prev=set(b['chosen'])==gold
            new=set(replay[i]['chosen'])==gold
            assert a['exact']==new
            counts[f'gold{len(gold)}']+=1
            counts[f'exact{len(gold)}']+=int(new)
            counts['exact']+=int(new)
            counts['compact']+=int(prev)
            counts['wins']+=int(new and not prev)
            counts['losses']+=int(prev and not new)
            if new!=prev:changes.append(dict(i=i-idx.start+1,id=a['id'],old=b['chosen'],new=a['chosen'],gold=a['gold']))
        lines(out/(split+'_changes.jsonl'),changes)
        summary[split]=dict(counts)
    return dict(ok=True,n=560,api=0,gpu=0,summary=summary)


if __name__=='__main__':
    dest=ROOT/sys.argv[1]
    dest.mkdir(exist_ok=False,parents=True)
    with (dest/'run.log').open('x',encoding='utf8') as f,redirect_stdout(f),threadpool_limits(1):
        try:
            dump(dest/'status.json',test(dest,ROOT/sys.argv[2]))
        except BaseException:
            traceback.print_exc(file=f)
            dump(dest/'status.json',dict(ok=False))
            raise
