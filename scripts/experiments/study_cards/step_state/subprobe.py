"""Verified supplemental comparisons on unmodified screening learners."""
from .transport import launch,access,validate
from . import DIR
from .io import read,use,sha,write,lines,rows
from .action_score import verify,decode,summary

def run(out,mode,panel,verified,source):
    spec=read(use(panel,'checks.json'))
    worker=DIR/'policy_gpu.py'
    tasks=rows(use(panel,'samples.jsonl'))
    n=spec['pilot']
    if mode=='pilot': part=tasks[:n]
    else:
        prior=read(use(verified,'verified.json'))
        assert mode=='rest' and prior['n']==n and prior['panel']==sha(use(panel,'samples.jsonl')) and prior['worker']==sha(worker)
        part=tasks[n:]
    launch(out,panel,part,dict(mode=mode,n=len(part)),{'policy_gpu.py':worker},
           f'{access.PY} -u policy_gpu.py {access.MODEL}',1000)
    # The current status is open until the supervisor signs. Validate the reassembled archive directly.
    a=rows(out/'result/actions.jsonl')
    assert len(part)==len(a) and read(out/'result/done.json')['updates']==0
    for x,y in zip(a,part,strict=True):
        assert all(x[k]==y[k] for k in ('i','arm','order')) and x['n']==len(y['ids'])
        verify(x)
    if mode=='rest':
        r=validate(verified)[1]
        a=rows(r/'actions.jsonl')+a
        old=rows(use(source,'samples.jsonl'))
        original=[x for x in rows(use(spec['source'],'samples.jsonl')) if x['part']=='pilot']
        cases=decode(original,a,['eq','names','text'])
        for x,y in zip(cases,old,strict=True):
            assert x['i']==y['i']
            x['pred'].update(y['pred'])
        lines(out/'paired.jsonl',cases)
        stat=summary(cases,[('teacher','text'),('teacher','names'),('names','eq'),('eq','public')])
        write(out/'metrics.json',stat)
        print({k:(x['both'],x['wrongfact']) for k,x in stat['arms'].items()})
    write(out/'verified.json',dict(n=len(part),worker=sha(worker),panel=sha(use(panel,'samples.jsonl'))))
