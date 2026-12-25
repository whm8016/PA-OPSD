"""Prove that the lesson was offered only to a frozen teacher; actual student trajectory may then diverge."""
from .common import *
import math,statistics
from collections import Counter,defaultdict
def run(out,certificate,audit):
    src=read(use(certificate,'verified.json'))
    assert src['ok'] and src['phase']=='second'
    pin,r,cfg,done=audit_gpu(src['stage'])
    record=read(use(audit,'report.json'))
    adm=pin['experience']
    assert adm in [record['entry']]+record['peers']
    ok=read(use(adm,'admit.json'))
    assert ok['plan']==record['lesson'] and ok['eligible'] and pin['parents'][src['seed']]==ok['parent']
    assert read(use(ok['parent_stage'],'weights.json'))['live_'+src['seed']]==ok['parent']
    assert ok['parent']['weights']!=pin['snapshot']==done['teacher']
    spec=read(use(ok['screen'],'plan.json'))
    expected={v['idx']:v for v in rows(use(pin['source'],'tasks.jsonl'))}
    arms=pin['arms'];assert arms==['continue','neutral','lesson']
    real=rows(ROOT/src['stage']/'payload/tasks.jsonl')
    for x in real:
        p=expected[x['idx']]
        assert x['public']==p['public'] and x['target']==p['target'] and x['example']==p['example']
        assert x['teachers']['continue']==p['teacher']
        for k in arms[1:]:
            assert spec[k] not in str(p)
            t=x['teachers'][k]
            assert t['messages'][0]==p['teacher']['messages'][0]
            assert t['messages'][1]['content']==p['teacher']['messages'][1]['content']+'\n'+spec[k]
            assert len(t['ids'])==len(p['teacher']['ids'])+44
    by=defaultdict(dict)
    for v in rows(r/'rollouts.jsonl'):
        i=v['idx']
        assert v['a']==.5 and v['student']==v['generator'] and v['frozen']==pin['snapshot']
        assert v['prompt']==expected[i]['public']['ids']
        by[i][v['arm']]=v
    trace=[]
    for i,arms0 in by.items():
        y=arms0['lesson']
        for key in ['continue','neutral']:
            x=arms0[key]
            assert all(y[k]==x[k] for k in ['idx','q','u','prompt','target','step','frozen','seed'])
            common=next((j for j,(a,b) in enumerate(zip(y['tokens'],x['tokens'])) if a!=b),min(len(x['tokens']),len(y['tokens'])))
            same=y['tokens']==x['tokens']
            first=y['step']==1
            if first:
                assert same and y['student_logp']==x['student_logp'] and y['student']==x['student']==ok['parent']['weights']
                assert y['ce']==x['ce'] and y['ce_grad']==x['ce_grad']
            assert y['teacher']!=x['teacher']
            t=y['teacher_logp'];u=x['teacher_logp']
            dist=[(math.exp(t[j])-math.exp(u[j])) for j in range(common)]
            trace.append(dict(q=x['q'],idx=x['idx'],ctrl=key,first=first,step=x['step'],same_tokens=same,length=len(t),
                   common=common,kl_lesson=y['kl'],kl_control=x['kl'],comparable_kl=first,
                   common_max_abs=max(map(abs,dist),default=None),common_l1=sum(map(abs,dist)),
                   changed_teacher=any(v!=0 for v in dist)))
    assert len(trace)==2*len(real)
    firsts=[x for x in trace if x['first']]
    assert len(firsts)==8 and all(x['changed_teacher'] for x in firsts)
    events={v['arm']:v for v in rows(r/'steps.jsonl') if v['step']==1}
    assert len(set(x['after'] for x in events.values()))==3
    z={}
    for key in ['continue','neutral']:
        s=[x for x in trace if x['ctrl']==key];first=[x for x in s if x['first']]
        z[key]=dict(identical=sum(x['same_tokens'] for x in s),changed_after_step1=sum(not x['same_tokens'] for x in s),
            first_draft_count=len(first),mean_abs_matched_probability=sum(x['common_l1'] for x in first)/sum(x['common'] for x in first),
            max_abs_matched_probability=max(x['common_max_abs'] for x in first),kl_lesson=statistics.mean(x['kl_lesson'] for x in first),
            kl_control=statistics.mean(x['kl_control'] for x in first))
    lines(out/'samples.jsonl',trace)
    write(out/'report.json',dict(source=certificate,audit=audit,seed=src['seed'],n=len(real),api=0,steps=0,first_different=True,
             facts=z,scope='Only the first batch shares all trajectory tokens, student and optimizer start'))
    print(src['seed'],len(real),z)
