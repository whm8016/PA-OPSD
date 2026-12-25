"""Observed draft coordinate vs. two-token contrast vs. sentence order. No supervised model update."""
from .common import *
from .score import category
from collections import Counter
import math
def projected(p_student,teacher,coefficient):
    assert 0<=p_student<=1 and 0<coefficient<=.5
    assert all(0<=p<=1 for p in teacher) and sum(teacher)<=1.000001
    return dict(wrong=(teacher[1]-p_student)*coefficient,relative=(teacher[0]-teacher[1])*coefficient,
                gap=teacher[0]-teacher[1],ratio=teacher[0]/max(1e-300,teacher[0]+teacher[1]))
def run(out,src):
    proof=read(use(src,'info.json'));v=read(use(proof['source'],'verified.json'))
    plan=read(use(v['panel'],'info.json'));seen=plan['seen']
    ledger=read(use(seen,'info.json'));train=read(use(ledger['train'],'verified.json'))
    cfg,r,_,_=audit_gpu(train['stage']);assert cfg['snapshot']==v['teacher']
    samples={t['idx']:t for t in rows(use(seen,'samples.jsonl'))}
    logs={z['idx']:z for z in rows(r/'rollouts.jsonl') if z['arm']=='live'}
    obs={z['idx']:z for z in rows(use(v['panel'],'tasks.jsonl'))}
    result=[]
    for t in rows(use(src,'samples.jsonl')):
        i=t['idx'];z=samples[i];x=logs[i];a=obs[i]
        assert t['q']==z['q']==x['q']==a['q']
        y=a['positive'];n=1-y;k=z['split'];j=z['offset']+k
        item=dict(idx=i,q=t['q'],layer=t['layer'],selected=t['original'],seen=t['observed'],step=x['step'],
              before=z['before'],yes=z['yes'],no=z['no'],sentence=z['flip'],exposed=t['observed'],length=t['n'])
        if not t['observed']:result.append(item);continue
        assert x['tokens'][:j]==a['cuts']['at']+a['answers'][y][:k]
        assert a['answers'][y][:k]==a['answers'][n][:k]
        student=math.exp(x['student_logp'][j]);w=math.exp(x['teacher_logp'][j]);b=t['original']
        assert math.isfinite(student) and student<=1
        if b in ('yes','no'):
            assert math.isclose(t['probs']['M'][int(b=='no')],w,rel_tol=3e-6,abs_tol=1e-10)
        g=(1-x['a'])/cfg['batch']/len(x['tokens'])
        M=projected(student,t['probs']['M'],g);N=projected(student,t['probs']['N'],g)
        assert math.isclose(M['relative']-N['relative'],t['exact_shift'],abs_tol=1e-12)
        for u in [M,N]:
            if b!='no':del u['wrong']
        actual=(w-student)*g
        assert abs(actual)<=x['kl_grad']['norms'][j]+1e-8
        item.update(M=M,N=N,sample_probability=student,teacher_sampled=w,position=j,
            direct_on_sample=actual,gradient_norm=x['kl_grad']['norms'][j],change=t['exact_shift'],
            split_tokens=[a['answers'][a0][k] for a0 in (y,n)],observed_token=x['tokens'][j],
            delta_ratio=M['ratio']-N['ratio'],delta_relative=M['gap']-N['gap'])
        result.append(item)
    report={}
    for layer in ('p','e','all'):
        group=[t for t in result if layer=='all' or t['layer']==layer];at=[t for t in group if t['seen']]
        report[layer]=dict(n=len(group),count=len(at),selected=Counter(t['selected'] for t in at),
             positive=sum(t['change']>0 for t in at),increasing_odds=sum(t['delta_ratio']>0 for t in at),
             samples_up=sum(t['direct_on_sample']>0 for t in at),disagree=[t['q'] for t in at if t['delta_ratio']*t['change']<0])
    lines(out/'samples.jsonl',result);write(out/'report.json',report)
    write(out/'info.json',dict(source=src,train=ledger['train'],n=len(result),steps=0,api=0))
    print(report)
