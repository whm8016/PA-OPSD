"""A formal run starts from scratch. Expose any drift from the discarded short update."""
from .common import *
def run(out,formal,short):
    a=read(use(formal,'verified.json'));b=read(use(short,'verified.json'))
    assert a['mode']=='formal' and b['mode']=='short' and a['ok'] and b['ok']
    assert all(a[k]==b[k] for k in ['seed','phase','gate','freeze','teacher_mode','teacher'])
    x,d,c,_=audit_gpu(a['stage']);y,e,f,_=audit_gpu(b['stage'])
    for k in ['batch','entry','lr','clip','policy_seed','arms','parents','source','experience','proof','plan']:
        assert x[k]==y[k]
    assert all(v==y['files'][k] for k,v in x['files'].items() if k!='tasks.jsonl')
    assert all(c[k]==f[k] for k in ['seed','torch','peft','transformers','device','dtype','gen','trainable'])
    events={(v['key'],v['step']):v for v in rows(d/'steps.jsonl')}
    ref={(v['key'],v['idx']):v for v in rows(d/'rollouts.jsonl')}
    flags=[]
    for r in rows(e/'steps.jsonl'):
        z=events[r['key'],r['step']]
        diff=[k for k in r if k!='peak' and z[k]!=r[k]]
        flags.append(dict(key=r['key'],step=r['step'],different=diff,weights=z['after']==r['after']))
    examples=[]
    for r in rows(e/'rollouts.jsonl'):
        z=ref[r['key'],r['idx']]
        diff=[k for k in r if z[k]!=r[k]]
        examples.append(dict(key=r['key'],idx=r['idx'],q=r['q'],step=r['step'],different=diff,same_tokens=z['tokens']==r['tokens']))
    count=4 if a['phase']=='material' else 6
    assert len(flags)==count and len(examples)==4*count
    if a['phase']=='material':
        assert x['material_plan']==y['material_plan']==a['material_plan']==b['material_plan']
        assert all(v['weights'] and not v['different'] for v in flags) and all(not v['different'] for v in examples)
    lines(out/'samples.jsonl',examples)
    report=dict(steps=flags,n=len(examples),formal=formal,short=short,exact_weights=sum(v['weights'] for v in flags),
        exact_rollout=sum(v['same_tokens'] for v in examples),all_fields=sum(not v['different'] for v in examples),api=0,updates=0)
    write(out/'check.json',report)
    print(report)
