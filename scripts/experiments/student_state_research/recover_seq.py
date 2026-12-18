"""Complete an interrupted seed. Preserve and verify the 25 already-complete month cells."""
from common import *
from deepfit import worker
from sequence_data import ARMS,EPOCH
def run(out,prior='seq_42_02',smoke='seq_smoke03',audit='seq_gradient01'):
    x=RUN/prior;new=source(smoke);z=source(audit)
    assert read(x/'status.json')['status']=='failed' and "assert mods['math.weight']>0" in (x/'failure.log').read_text('utf8')
    old=read(x/'settings.json');cfg=read(new/'settings.json')
    assert read(new/'verified.json')['smoke'] and read(x/'config.json')['args'][:2]==['all','42']
    assert old==read(source('seq_314_02')/'settings.json')==read(source('seq_2026_02')/'settings.json')
    for k,digest in cfg['code'].items():
        checkfile(HERE/k,digest)
        if k!='deepfit.py':assert old['code'][k]==digest
    assert {**old,'code':cfg['code']}==cfg
    assays=read(z/'verified.json')
    assert all(row['step']==2 and row['grad']>0 for row in assays if row['coded'])
    assert read(new/'inputs.json')==read(x/'inputs.json')
    assets=[x/'config.json',x/'status.json',x/'failure.log',x/'settings.json',new/'status.json',z/'status.json']
    logs=[];seed=42
    assert len(list(x.glob('*_checks.json')))==25
    for f in [0,1,3,4,5]:
        for month in MONTHS:
            prefix=f'42_{f}_{month}_'
            info=read(x/(prefix+'checks.json'))
            assert info['seed']==42 and info['month']==month and info['fold']==f
            assert set(info['stats'])==set(ARMS)
            assert all(a['first']['first_weight_change']>0 and a['examples']==EPOCH*info['tr'] for a in info['stats'].values())
            with np.load(x/(prefix+'pred.npz')) as pr,np.load(x/(prefix+'samples.npz')) as ids:
                assert np.array_equal(pr['i'],ids['te']) and len(ids['te'])==info['items']
                for k,a in info['check_loss'].items():
                    assert abs(-np.log(np.where(pr['y'],pr[k],1-pr[k])).mean()-a)<1.e-11
            for ext in ('params.npz','pred.npz','samples.npz','checks.json'):
                p=x/(prefix+ext)
                assets.append(p);shutil.copyfile(p,out/p.name)
                checkfile(out/p.name,sha(p))
            logs.append(dict(f=f,month=month,seed=seed,n=info['items'],steps=sum(a['steps'] for a in info['stats'].values()),
                             elapsed=info['elapsed'],reused=prior))
    sign(out,assets)
    save(out/'settings.json',cfg)
    save(out/'reused.json',dict(original=old,prior=prior,refit_fold=2,reused_cells=len(logs),seed=42))
    logs+=worker((out,'all',2,42,cfg['features'],cfg['donors'],cfg['semantic'],cfg['code']))
    assert len(logs)==30 and sum(t['n'] for t in logs)==78280
    for r in assays:
        if r['coded']:
            a=read(out/'42_2_2021-01_checks.json')['stats'][r['kind']]['math_signal']
            assert a=={k:r[k] for k in a}
    lines(out/'samples.jsonl',logs)
    summary=dict(seed=seed,mode='all',smoke=False,fits=180,refitted=30,reused=150,n=78280,steps=sum(t['steps'] for t in logs))
    save(out/'verified.json',summary);print(summary)
