"""No training. Same student, reversed display, raw vs accurate or permuted equations."""
from .transport import launch,access
from .io import sha,rows,read,use
from . import DIR

def run(out,mode,panel,verified=None):
    spec=read(use(panel,'checks.json'))
    worker=DIR/'policy_gpu.py'
    assert spec['tokenizer']==read(use('preflight01','ready.json'))['base']['tokenizer.json']
    tasks=rows(use(panel,'samples.jsonl'))
    n=spec['pilot']
    if mode=='pilot': tasks=tasks[:n]
    else:
        assert mode=='rest'
        prior=read(use(verified,'verified.json'))
        assert prior['n']==n and prior['worker']==sha(worker) and prior['panel']==sha(use(panel,'samples.jsonl'))
        tasks=tasks[n:]
    assert len(tasks)%6==0
    launch(out,panel,tasks,dict(mode=mode,n=len(tasks)),{'policy_gpu.py':worker},
       f'{access.PY} -u policy_gpu.py {access.MODEL}',1000)
