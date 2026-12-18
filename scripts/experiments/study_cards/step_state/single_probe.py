"""Reuse the verified inference worker. Only its first generated token is a label."""
from .transport import launch,validate,access
from . import DIR
from .action_score import verify
from .io import read,rows,use,sha,write,lines
def run(out,source):
    tasks=rows(use(source,'samples.jsonl'))
    w=DIR/'policy_gpu.py'
    assert sha(w)==read(use('gate02','verified.json'))['worker']
    assert len(tasks)==155 and all(r['arm']=='single' for r in tasks)
    launch(out,source,tasks,dict(mode='single',n=len(tasks)),{'policy_gpu.py':w},
       f'{access.PY} -u policy_gpu.py {access.MODEL}',1000)
    results=rows(out/'result/actions.jsonl')
    meta=read(use(source,'checks.json'))
    labels=read(use(source,'mapping.json'))
    held=hits=free=0
    for a,b in zip(tasks,results,strict=True):
        assert a['i']==b['i'] and b['n']==len(a['ids'])
        verify(b)
        r=labels[str(a['i'])]
        r['qwen']=b['action'][0]
        if str(a['i']) not in meta['train']:
            held+=1;hits+=int(r['qwen']==r['oracle']);free+=int(b['trace'][0][-1]==b['tokens'][0])
    assert held==54
    write(out/'mapping.json',labels)
    write(out/'scores.json',dict(source=source,n=held,correct=hits,free=free))
    print(hits,held,free)
