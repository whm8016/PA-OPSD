"""Audit same-prefix routing, reductions, gradient support, teacher and reload records."""
import math,copy
from . import *
from .plan import SPECS

def verify(job,c,fit):
    out=job/'result'
    m=read(out/'done.json');steps=rows(out/'steps.jsonl');roll=rows(out/'rollouts.jsonl')
    mode,online,feedback=SPECS[c['arm']]
    assert len(steps)==m['steps']==len(fit)//4 and len(roll)==len(fit)
    stops=read(out/'initial.json')['stops']
    changed=extra=total_ce=total_kl=0
    for x,y in zip(fit,roll,strict=True):
        p=prompt(x['public'])
        assert x['id']==y['id'] and x['kind']==y['kind'] and x['i']==y['i']
        assert p==y['prompt'] and y['student_offset']==len(p)-1 and y['input_shift_verified']
        first=mode=='first' and x['kind']!='X'
        changed+=int(first)
        g,keep=(x['corr']['gold'],x['corr']['keep']) if first else (x['full'],[1]*len(x['full']))
        assert g==y['gold'] and keep==y['keep'] and (g[-1] in stops)==(not first)
        assert keep==[0]*(len(g)-sum(keep))+[1]*sum(keep) and 0<sum(keep)<=len(g)
        assert not any(v in stops for v in g[:-1])
        total_ce+=sum(keep)
        cg=y['ce_gradient']
        assert len(cg)==len(g) and max(cg)>0 and all((k or v==0.) and math.isfinite(v) for v,k in zip(cg,keep))
        assert 0<=y['ce_error']<.012 and y['ce']>=0
        assert y['kl_weight']==(.5 if online else 0.) and y['ce_weight']==1.-y['kl_weight']
        wt=y['ce_weight'];loss=wt*y['ce']
        inc=feedback and x['kind']!='X'
        assert inc==y['extra']
        if online:
            s=y['tokens'];t=copy.deepcopy(x['teacher'])
            if inc:t[-1]['content']+=x['extra']
            assert prompt(t)==y['teacher'] and y['teacher_offset']==len(y['teacher'])-1
            assert 0<len(s)<=192 and not set(s[:-1]).intersection(stops) and (len(s)==192 or s[-1] in stops)
            assert engine().decode(s,skip_special_tokens=True)==y['response']
            assert y['kl_range']==[0,len(s)] and len(y['kl_gradient'])==len(s) and max(y['kl_gradient'])>0
            assert all(math.isfinite(v) for v in y['kl_gradient']) and 0<=y['kl_error']<.012
            assert y['kl']>=-.00001
            loss+=.5*y['kl'];total_kl+=len(s);extra+=int(inc)
        else:assert y['tokens'] is None and y['teacher'] is None and y['kl'] is None and not y['kl_gradient']
        assert math.isfinite(loss) and abs(loss-y['loss'])<1e-7
    for i,z in enumerate(steps):
        assert z['updated'] and z['batch']==i+1 and z['seed']==42+4*i and z['examples']==4
        assert z['lr']==5e-5 and 0<z['grad']<math.inf and 0<z['logit_delta']<math.inf
        assert z['teacher_logits_equal']==(True if online else None)
    first=steps[0]['first_fingerprint']
    assert first!=m['initial'] and first['params']==392
    if c['short']:assert first==m['final']
    assert len(m['norms'])==196 and all(0<x['frobenius']<math.inf for x in m['norms'].values())
    reload,=rows(out/'reload.jsonl')
    assert reload['fingerprint']==m['final'] and reload['logits_equal'] and reload['erased_and_restored']
    active=3 if c['short'] else 29
    assert changed==(active if mode=='first' else 0) and extra==(active if feedback else 0)
    if not c['short']:
        data=read(R/'data02/verified.json')
        same_tokens=data['first']+data['fallback'] if mode=='first' else data['demo']
        assert total_ce==same_tokens and c['plan']==sha(R/'plan.json')
        assert sha(R/'data02/verified.json')==read(R/'plan.json')['definition']['data']
    return dict(step1=first['weights_sha256'],changed_first=changed,feedback=extra,ce_tokens=total_ce,kl_tokens=total_kl,
        ce_err=max(v['ce_error'] for v in roll),kl_err=max(v['kl_error'] or 0 for v in roll),
        maxgrad=max(v['grad'] for v in steps),mindelta=min(v['logit_delta'] for v in steps),
        reloaded=True,teacher_unchanged=True,adapter=sha(out/'adapter/adapter_model.safetensors'))
