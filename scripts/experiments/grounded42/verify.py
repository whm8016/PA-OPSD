"""Reconstruct target and public tokens, verify identity, updates and deployment."""
import math,sys
from . import (R,J,JS,START,CFG,DEVICES,TEACHER,ARMS,CE,EOS,read,rows,sha,dump,inputs,fixture)
from . import EXTENDED
from ..tutor_harness20.design import ids,encode,tokenizer
from ..opd_evolution_research.content_deck import ARCH,REFERENCE
from ..opd_evolution_research.endpoint import measure

def verify(j):
    p=j/'payload'
    b=read(p/'bind.json')
    k=b['key']; ce=k in CE; sm=b['smoke']
    assert k in EXTENDED and b['ce_only']==ce and b['deterministic'] and b['uuid']==DEVICES[b['port']]
    assert b['start']==START and b['config']==CFG and b['teacher']==TEACHER
    assert b['plan']==sha(R/'plan.json') and sha(p/'dev.jsonl')==sha(J/'dev.jsonl')
    for f,h in b['sha'].items():
        assert sha(p/f)==h
    pins=read(R/'plan.json')['components']
    assert all(sha(p/f)==pins[f] for f in ('gpu.py','deterministic.py','code.zip'))
    assert sha(p/'learn.py')==pins['train_ce.py' if ce else 'learn.py']
    if ce:assert sha(p/'original.py')==pins['learn.py']
    v=read(j/'returned.json')
    assert v['exit']==0 and sha(j/'return.tar')==v['archive']
    assert all(sha(j/f)==h for f,h in v['files'].items())
    d=j/'result'
    m=read(d/'done.json')
    assert m['parent']==START and m['teacher']==TEACHER and m['smoke']==sm
    assert m['student']==sha(d/'adapter/adapter_model.safetensors') and m['student'] not in (START,TEACHER)
    assert m['params']==392 and len(m['norms'])==196 and m['seed']==42 and m['tokenizer_eos']==EOS
    assert m['lr']==5e-5 and m['weight_decay']==0 and m['reload']
    norm=[x['frobenius'] for x in m['norms'].values()]
    assert all(0<x<math.inf for x in norm)
    first=read(d/'step1.json')
    assert first['params']==392 and first['numel']==20185088 and first['deterministic'] and first['cublas']==':4096:8'
    n,t=(4,4) if sm else (128,140)
    r=rows(d/'rollouts.jsonl'); st=rows(d/'steps.jsonl'); a=rows(d/'responses.jsonl')
    assert len(st)==m['steps']==n//4 and len(r)==n and len(a)==t
    fit=fixture(k); batch=rows(p/'fit.jsonl')
    old=rows(J/'b02/result/rollouts.jsonl')
    for x,y in zip(fit,batch,strict=True):
        if ce:
            assert set(y)=={'public','content','prediction','id','gold','keep'}
            assert all(x[l]==y[l] for l in ('id','prediction','public','content'))
            assert y['gold']==ids(x['content'])+[EOS] and y['keep']==[1]*len(y['gold'])
        else: assert x==y
    for i,(x,y,z) in enumerate(zip(fit[:n],r,old[:n],strict=True)):
        assert x['id']==y['id']==z['id'] and y['prompt']==encode(x['public'])==z['prompt']
        gold=ids(x['content'])+[EOS]
        assert y['tokens' if ce else 'gold']==gold and y['keep']==[1]*len(gold)
        if k=='rawce':assert z['gold']==gold
        assert len(y['ce_gradient'])==len(gold) and max(y['ce_gradient'])>0 and math.isfinite(y['loss'])
        assert all(0<=w<math.inf for w in y['ce_gradient'])
        if ce:
            assert not {'teacher','kl','weight'}&set(y)
            if i<4: assert y['gradient_error']<.012
        else:
            assert y['teacher']==encode(x['teacher'])!=y['prompt']
            if i<4:assert y['tokens']==z['tokens']
            if k in ('clean','trim'):
                assert y['teacher']==z['teacher']
                if i<4: assert y['kl_gradient']==z['kl_gradient'] and y['kl']==z['kl']
            assert len(y['kl_gradient'])==len(y['tokens'])<=192 and max(y['kl_gradient'])>0
            assert all(0<=w<math.inf for w in y['kl_gradient'])
            assert math.isclose(y['weight'],.5,abs_tol=3e-8) and math.isclose(y['loss'],y['ce']+y['weight']*y['kl'])
    for i,x in enumerate(st):
        assert x['batch']==i+1 and x['active_groups']==4 and x['base_equal'] and x['updated']
        assert 0<x['grad']<math.inf and 0<x['logit_delta']<math.inf
        assert x['direct_grad']==r[4*i]['ce_gradient' if ce else 'kl_gradient']
        assert x['tokens']==sum(len(y['tokens']) for y in r[4*i:4*i+4])
        if ce:assert x['teacher_gradients']==0 and x['student_change']>0
    base=rows(J/'baseline.jsonl')[:t]
    if sm:
        assert all(all(x[f]==y[f] for f in x) for x,y in zip(rows(d/'before.jsonl'),base,strict=True))
    else:
        pilot=R/j.name.replace('_fit','_smoke')
        assert read(pilot/'payload/bind.json')==dict(b,smoke=True)
        assert read(pilot/'result/step1.json')==first
        assert rows(pilot/'result/steps.jsonl')==st[:1] and rows(pilot/'result/rollouts.jsonl')==r[:4]
    for x,y in zip(a,base,strict=True):
        assert all(x[f]==y[f] for f in ('id','prediction','prompt'))
        assert len(x['tokens'])<=192 and tokenizer().decode(x['tokens'],skip_special_tokens=True)==x['content']
    assert sha(ARCH/'gold.jsonl')==REFERENCE
    ref={x['_key']:x['diagnosis'] for x in rows(ARCH/'gold.jsonl')}
    diag=measure([ref[x['id']] for x in a],[x['prediction'] for x in a])
    if not sm:assert diag==read(J/'b02/verified.json')['diagnosis_fixed_offline']
    report=dict(arm=k,smoke=sm,step1=first,steps=len(st),fit=n,n=t,start=START,teacher=TEACHER,
        student=m['student'],sha=sha(d/'responses.jsonl'),diagnosis_fixed_offline=diag,api=0,
        device=b['uuid'],bind=sha(p/'bind.json'),grad_min=min(x['grad'] for x in st),grad_max=max(x['grad'] for x in st),
        seconds=m['seconds'],empty=sum(not x['content'].strip() for x in a),cap=sum(len(x['tokens'])==192 for x in a),
        ce=sum(len(x['ce_gradient']) for x in r),ce_active=sum(v>0 for x in r for v in x['ce_gradient']),
        kl=sum(len(x.get('kl_gradient',[])) for x in r),kl_active=sum(v>0 for x in r for v in x.get('kl_gradient',[])),
        teacher_frozen=True,l2=math.sqrt(sum(x*x for x in norm)),first_replayed=not sm)
    if not (j/'verified.json').exists():dump(j/'verified.json',report)
    assert read(j/'verified.json')==report
    print('verified',j,n,t,report['grad_min'],report['l2'])
    return report
if __name__=='__main__':
    for name in sys.argv[1:]:verify(R/name)
