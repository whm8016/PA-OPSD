"""Quarantine the failed PEFT context switch and verify the corrected independent rerun."""
from .common import *
def run(out,fail,verified):
    d=ROOT/fail
    assert read(d/'status.json')['status']!='done'
    assert read(d/'result/status.json')['status']=='failed'
    er=read(d/'result/status.json')['error']
    assert 'p.requires_grad==intended' in er and 'check_model' in er
    failed_pin=read(d/'payload/bind.json')
    test=read(use(verified,'verified.json'))
    assert test['ok'] and test['mode']=='pilot' and test['teacher_mode']=='base'
    pin,f,cfg,done=audit_gpu(test['source'])
    for k in ('stage','size','snapshot','base','teacher_mode','dataset','conditions','planned_updates','weights'):
        if k!='stage':assert pin[k]==failed_pin[k]
    assert not cfg['trainable'] and not done['updates'] and done['restoration']['origin']['trainable']==0
    before=d/'result/outputs.jsonl';after=f/'outputs.jsonl'
    assert rows(before)==rows(after) and len(rows(after))==24
    lines(out/'samples.jsonl',[dict(idx=v['idx'],arm=v['arm'],n=len(v['tokens']),tokens_match=True) for v in rows(after)])
    receipt=dict(failed=fail,verified=verified,hashes=[sha(before),sha(after)],changed_flags=done['restoration']['origin']['restored'],
            disabled=done['slots']['origin']['disabled'],final_trainable=0,steps=0,api=0,reproduced=len(rows(after)))
    write(out/'audit.json',receipt);print(receipt)
