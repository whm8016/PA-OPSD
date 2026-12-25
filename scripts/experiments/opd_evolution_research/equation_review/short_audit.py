"""Supplementary forensic test for an absolute BF16 log-p disagreement at variable sequence lengths."""
from .common import *
from .ship import verify
from .update_check import digest_state,changed,validate_loss
def run(out,before,checked):
    ok=read(use(checked,'verified.json'))
    p1,r1,s1,d1=verify(before)
    p,r,s,d=verify(ok['folder'])
    assert rows(p1/'tasks.jsonl')==rows(p/'tasks.jsonl') and s1['mode']==s['mode']=='update_smoke'
    assert d1['init']==d['init'] and d1['shifts']==d['shifts']
    assert rows(r1/'samples.jsonl')==rows(r/'samples.jsonl')
    _,init=digest_state(r/'init.safetensors')
    for name in s['arms']:
        assert d1['arms'][name]['hash']==d['arms'][name]['hash']
        m,w=digest_state(r1/(name+'.safetensors'))
        assert m==d1['arms'][name]['hash']
        changed(init,w,d['arms'][name]['delta'])
    data=[];active={};diff={}
    for a,t in zip(rows(r1/'updates.jsonl'),rows(r/'updates.jsonl'),strict=True):
        assert all(a[k]==t[k] for k in a if k not in ('peak','seconds'))
        if t['step']==1:
            for key in ('causal_ce','causal_kl','causal_teacher'):
                for v in t.get(key,[]):data.append(dict(arm=t['arm'],path=key,**v))
        else:
            active[t['arm']]=t['active_difference']
            diff[t['arm']]=t['grad']['norm']
    assert len(data)==21 and min(active.values())>0
    lines(out/'samples.jsonl',data)
    z=dict(same_logits_on_changed_future=sum(t['future']==0 for t in data),n=len(data),
           minimum_visible_change=min(t['visible'] for t in data),
           changed_length_error=ok['shifts'],student_effect=active,
           same_replay=True,identical_weights=True,source=before,check=checked,api=0)
    write(out/'verified.json',z)
    print(z)
