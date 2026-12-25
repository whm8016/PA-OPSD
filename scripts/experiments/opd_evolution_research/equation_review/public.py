"""Ship only the two question versions and verified LoRA deltas, never external solutions."""
from .common import *
from . import ship
from .ship import remote
PLAN='外部读出约定.md'
def data():
    m=read(use('roles_shift01','verified.json'))
    assert m['ts']==sha(DIR/'alternative.tsv') and m['panel']=='inputs02'
    orig=rows(use(m['panel'],'ext.jsonl'))
    other=rows(use('roles_shift01','rephrased.jsonl'))
    assert (len(orig),len(other))==(83,74)
    return [dict(t,role_id=v) for v,z in enumerate([orig,other]) for t in z]

def bundle(checks):
    models={};paths={};seed=None
    for tag in checks:
        c=read(use(tag,'verified.json'))
        assert c['passed'] and c['mode'] in ('first','second')
        if seed is None:seed=c['trial']
        assert seed==c['trial']
        p,r,s,d=ship.verify(c['folder'])
        for name,meta in c['arms'].items():
            assert name not in models and meta['final']==d['arms'][name]['hash']
            models[name]=meta['final']
            paths[name+'.safetensors']=r/(name+'.safetensors')
        paths['train_policy.py']=p/'train_policy.py'
    assert all(k in models for k in ['ce','fixed','live'])
    return models,paths,seed

def run(out,pre,mode,ok,*checks):
    assert mode in ('public_smoke','public_read')
    tasks=data()
    a,paths,seed=bundle(checks)
    code={**ship.sources(),'public_gpu.py':DIR/'public_gpu.py','train_policy.py':paths.pop('train_policy.py')}
    submit={k:sha(v) for k,v in code.items()}
    if mode=='public_smoke':
        assert ok=='-' and seed==42
        tasks=tasks[:8]
    else:
        gate=read(use(ok,'verified.json'))
        assert gate['passed'] and gate['code']==submit and gate['mode']=='public_smoke'
        assert gate['arms']==list(a)
    spec=dict(mode=mode,checks=checks,trial=seed,batch=8,models=a,code=submit,
              display=sha(ROOT/PLAN),training=sha(ROOT/'训练约定.md'))
    ship.run_payload(out,pre,spec,tasks,dict(code,**paths),remote.PY+' -B -u public_gpu.py '+remote.MODEL,3000)
