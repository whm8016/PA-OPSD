"""Bind exact V3 source, base, inputs and pinned configuration to a standalone experiment."""
from .transport import launch,access
from . import DIR,ROOT
from .io import sha,use,read,rows,lines,write

def sources():
    root=DIR.parent.parent/'action_distillation'
    return {'policy_gpu.py':DIR/'policy_gpu.py','v3.py':root/'v3.py','train.py':root/'train.py','train_policy.py':DIR/'train_policy.py'}

def run(out,mode,inputs,rep,valid=None):
    cfg=read(use(inputs,'checks.json'))
    rep=int(rep)
    assert rep in cfg['seeds'] and cfg['prompt']==sha(DIR/'coach.py')
    assert cfg['plans']==[sha(ROOT/k) for k in ('一代训练约定.md','教学动作约定.md')]
    train=rows(use(inputs,f'seed{rep}.jsonl'))
    disc=rows(use(inputs,'discover.jsonl'))
    files=sources()
    src={k:sha(v) for k,v in files.items()}
    if mode=='smoke':train=train[:cfg['batch']];disc=disc[:8]
    else:
        assert mode=='fit' and valid
        ok=read(use(valid,'verified.json'))
        assert ok['training_files']==src and ok['passed'] and ok['mode']=='smoke' and ok['panel']==sha(use(inputs,'samples.jsonl'))
    lines(out/'discovery.jsonl',disc)
    spec=dict(mode=mode,n=len(train),discover=len(disc),rep=rep,training_files=src,plans=cfg['plans'],
              **{k:cfg[k] for k in ('rank','batch','lr','arms')})
    launch(out,inputs,train,spec,dict(files,**{'discover.jsonl':out/'discovery.jsonl'}),
       f'{access.PY} -u v3.py step-state {access.MODEL}',1200 if mode=='smoke' else 5600)
