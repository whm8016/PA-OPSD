"""Run exact-prefix verification with the recovered, SHA-verified checkpoints."""
from .launch_train import sources
from .transport import launch,validate,access
from .io import sha,read,write,use,lines,rows
from . import ROOT,DIR

def origin(verifiers,arms):
    models={}
    for name in verifiers:
        ok=read(use(name,'verified.json'))
        assert ok['passed'] and ok['mode'] in ('fit','evolve')
        folder=ok['source']
        p,r,s,c,d=validate(folder)
        remote=read(use(folder,'launched.json'))['remote'].split('/')[-1]
        for arm in (arms if arms else list(ok['arms'])):
            tag=arm+'_'+str(ok['seed'])
            assert tag not in models
            digest=sha(r/arm/'adapter_model.safetensors')
            assert digest==ok['arms'][arm]['actual_hash']
            models[tag]=dict(remote=remote,arm=arm,state=ok['arms'][arm]['end'],sha=digest,verified=name)
    return models

def run(out,panel,phase,verified,flavor,*verifiers):
    cfg=read(use(panel,'checks.json'))
    assert cfg['prompt']==sha(DIR/'coach.py')
    assert cfg['mode'] in ('validate','external','flip','replacement') and phase in ('smoke','full')
    tasks=rows(use(panel,'samples.jsonl'))
    teacher=cfg['mode']=='validate'
    smoke=phase=='smoke'
    assert (teacher and flavor=='live') or (not teacher and flavor in ('full','follow','facts'))
    if cfg['mode']=='replacement':
        assert flavor in ('full','follow') and cfg['plan']==sha(ROOT/'检索接入模型约定.md')
    models=origin(verifiers,['live'] if teacher else None)
    if flavor=='full':models={'base':'base',**models}
    if flavor=='facts':models={k:v for k,v in models.items() if k.split('_')[0] in ('ce','live','off','note','continuation','blank','guard','slotblank','slotnote','hard')}
    files=dict(sources(),**{'tree_gpu.py':DIR/'tree_gpu.py'})
    hashes={k:sha(f) for k,f in files.items()}
    branch=6
    if smoke:
        part=tasks[:2*len(cfg['kinds'])*2]
        models=dict(list(models.items())[:2])
    else:
        ok=read(use(verified,'verified.json'))
        assert ok['smoke'] and ok['train_code']==hashes and ok['batch']==branch
        assert ok['panel']==sha(use(panel,'samples.jsonl'))
        part=tasks
    spec=dict(mode=cfg['mode'],smoke=smoke,src=hashes,n=len(part),branch_batch=branch,
        greedy=True,lattice=cfg['mode'] not in ('flip','replacement'),models=models,flavor=flavor)
    launch(out,panel,part,spec,files,f'{access.PY} -u tree_gpu.py {access.MODEL}',1600 if smoke else 6400)
