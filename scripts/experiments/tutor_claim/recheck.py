"""No training modules imported. Validate the source of the gradients and the actual common checkpoint."""
from .build import *
from collections import Counter
import math
def run(o):
    o.mkdir();b=o.parent
    a=b/'short03/result';d=b/'fit02/result'
    pre=rows(a/'grad.jsonl')
    first=rows(d/'grad.jsonl')[:4]
    assert len(first)==len(pre)==4
    for i,(u,v) in enumerate(zip(pre,first)):
        assert u==v and u['step']==1 and u['tag']=='live'
    short=rows(a/'steps.jsonl')[0];main=rows(d/'steps.jsonl')[0]
    assert short==main
    fork=read(d/'fork.json')
    assert read(d/'static_inherits.json')==read(d/'shadow_inherits.json')==dict(fork,source='live')
    assert rows(d/'live_round2.jsonl')==rows(d/'static_round2.jsonl')
    assert read(d/'static_end.json')['sha']==read(d/'shadow.json')['sha']
    pr=read(b/'check_fit02/passed.json')
    assert pr['passed']
    feedback=rows(d/'feedback.jsonl')
    choose=lambda tag,i:next(x for x in feedback if x['tag']==tag and x['rnd']==i)
    groups=['live','static','pool','ce']
    raw=rows(d/'grad.jsonl')
    trace=[]
    for step in range(1,7):
        live=[x for x in raw if x['step']==step and x['tag']=='live']
        fixed=live if step<=2 else [x for x in raw if x['step']==step and x['tag']=='static']
        assert len(live)==len(fixed)==4
        for u,v in zip(live,fixed):
            assert all(u[k]==v[k] for k in ('labels','i','step'))
            trace.append(dict(step=step,i=u['i'],live=u['scale'],static=v['scale'],same=u['scale']==v['scale'],loss_live=u['loss'],loss_static=v['loss']))
    first_change=next((x['step'] for x in trace if not x['same']),None)
    for t in trace:add(o/'matched.jsonl',t)
    checks=read(b/'audit_fit02/passed.json')['arms']
    for k in groups:
        assert checks[k]['steps']==6 and checks[k]['plus']==549 and checks[k]['negative']==(0 if k=='ce' else 435)
    assert all(choose('static',i)['weights']==choose('live',1)['weights'] for i in (2,3))
    assert all(choose('pool',i)['weights']==choose('live',1)['weights'] for i in (1,2,3))
    if first_change is None:
        assert checks['static']['sha']==checks['live']['sha']
    else:
        assert checks['static']['sha']!=checks['live']['sha']
    result=dict(same_first=True,checkpoint=fork,same_round2=True,shadow=True,first_change=first_change,weights_changed=sum(not x['same'] for x in trace),n=len(trace))
    write(o/'result.json',result);print(result)
if __name__=='__main__':run(Path(sys.argv[1]))
