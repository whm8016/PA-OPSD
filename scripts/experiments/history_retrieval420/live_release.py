"""Freeze trusted local rank and diagnosis assets. Rebuild all public inputs from scratch."""
import sys, shutil, tempfile, json
from importlib.metadata import version
from pathlib import Path
import joblib
from . import live
from .live_gpu import ROOT,sha,dump,read,rows

ASSETS=('weights.json','paths.json','diagnosis.joblib')
def manifest(b):
    source=Path(__file__).parent
    files=[source/x for x in ('live.py','live_release.py','audit.py','embed.py')]
    files.extend(source.parent/'study_cards'/x for x in (
        'harness/features.py','harness/learn.py','classifier_content.py','router_packet.py','content_opsd.py'))
    return dict(version='retain-35-v1',features=live.NAMES,arm='retain',
                assets={x:sha(b/x) for x in ASSETS},
                code={x.name:sha(x) for x in files},
                dependencies={k:version(k) for k in ['scikit-learn','numpy','scipy','joblib']})

def verify(b):
    if read(b/'release.json')!=manifest(b):
        raise ValueError('Harness release mismatch')
    w=read(b/'weights.json')['rank']['weights']
    if len(w)!=len(live.NAMES) or not live.np.isfinite(w).all():
        raise ValueError('Invalid rank weights')

def run(out):
    fit=ROOT/'fit420a'
    b=out/'bundle'
    b.mkdir()
    assert read(fit/'config.json')['features']==live.NAMES
    for x in ASSETS[1:]:shutil.copyfile(fit/x,b/x)
    dump(b/ASSETS[0],dict(rank=dict(weights=read(fit/ASSETS[0])['rank']['weights'])))
    dump(b/'release.json',manifest(b))
    model=live.Harness(b)
    with tempfile.TemporaryDirectory(dir=out) as t:
        copy=Path(t)/'test'
        shutil.copytree(b,copy)
        (copy/'weights.json').write_text('{}')
        try:live.Harness(copy)
        except ValueError as e:assert 'mismatch' in str(e)
        else:raise AssertionError('altered artifact accepted')
    raw=rows(ROOT/'pool01/public.jsonl')
    truth=rows(fit/'train_retain.jsonl')+rows(fit/'dev_retain.jsonl')
    route=rows(fit/'blind.jsonl')
    assert len(set(x['sample_id'] for x in raw))==len(raw)==560
    folds={j:(read(fit/f'fold{j}.json')['rank']['weights'],joblib.load(fit/f'fold{j}.joblib')) for j in range(1,6)}
    dump(out/'config.json',dict(api=0,release=sha(b/'release.json'),inputs=sha(ROOT/'pool01/public.jsonl'),fit=str(fit),source=sha(Path(__file__))))
    with (out/'replay.jsonl').open('x',encoding='utf8') as log:
        for i,(x,y,z) in enumerate(zip(raw,truth,route,strict=True)):
            assert x['sample_id']==y['id']==z['id'] and len(x['messages'])==2
            j=z['fold']
            if i<420:
                assert j in folds and i in read(fit/'config.json')['groups'][j-1]['held']
                w,m=folds[j]
                r=live.prepare(x,model.paths)
                options,_,label=live.policy(r,dict(rank=w),m)
                assert options['retain']==z['options']['retain']
                result=live.render(r,options['retain'],label)
            else:
                assert j==0
                result=model.predict(x,'retain')
            assert {k:result[k] for k in y}==y,(i,y['id'])
            print(json.dumps(dict(fold=j,**result),ensure_ascii=False),file=log)
            if i%100==0:print(i,flush=True)
    dump(out/'status.json',dict(train_oof=420,dev=140,public_mismatch=0,tamper_rejected=True,api=0))
if __name__=='__main__':run(Path(sys.argv[1]))
