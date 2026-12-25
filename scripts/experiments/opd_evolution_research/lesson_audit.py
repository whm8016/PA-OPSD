"""Independently recover prompt boundaries, provenance, and sensitivity of the teacher screen."""
from .common import *
from collections import Counter
def run(out,adm,*other):
    report=read(use(adm,'admit.json'));stage=report['screen']
    candidate=read(use(stage,'plan.json'));pv=read(use(stage,'info.json'))
    assert report['eligible'] and report['plan']==sha(use(stage,'plan.json'))==pv['plan']
    prior=read(use(report['math'],'info.json'));raw=read(use(prior['source'],'verified.json'))
    assert raw['panel']==stage and raw['n']==66 and raw['scope']=='screen' and raw['ok']
    assert sha(use(adm,'teaching.jsonl'))==sha(use(stage,'teaching.jsonl'))
    train=read(use(pv['freeze'],'ready.json'))['stage']
    tasks={r['idx']:r for r in rows(use(train,'tasks.jsonl'))}
    roles=read(use(pv['roles'],'info.json'))
    all0=[]
    for part,items,k in [('fit','teaching','teachers'),('validation','tasks','prompts')]:
        entries=rows(use(stage,items+'.jsonl'))
        assert sorted(z['idx'] for z in entries)==roles[part]
        for t in entries:
            r=t[k];a,b,c=[r[key] for key in pv['conditions']]
            assert a['messages'][0]==b['messages'][0]==c['messages'][0]
            assert all(prompt(v['messages'])==v['ids'] for v in r.values())
            for name in ('lesson','neutral'):
                assert a['messages'][1]['content']+'\n'+candidate[name]==r[name]['messages'][1]['content']
            if part=='fit':
                x=tasks[t['idx']]
                assert a==x['teacher']
                assert all(candidate[name] not in json.dumps(x,ensure_ascii=False) for name in ('lesson','neutral'))
            assert len(b['ids'])==len(c['ids'])
            delta=len(b['ids'])-len(a['ids'])
            assert delta==44
            off=next(j for j,(u,v) in enumerate(zip(b['ids'],c['ids'])) if u!=v)
            assert off==len(a['ids'])-5
            assert b['ids'][-5:]==c['ids'][-5:]==a['ids'][-5:]
            all0.append(dict(idx=t['idx'],part=part,orig=len(a['ids']),extra=delta,alone=pv['extra'],first_change=off,
                 hash={a:hashstr(json.dumps(b['ids'])) for a,b in r.items()}))
    for step in other:
        cp=read(use(step,'admit.json'))
        assert all(cp[k]==report[k] for k in ('screen','claims','gate','freeze','math','eligible','totals','plan'))
        assert cp['parent']['weights']!=report['parent']['weights']
        assert sha(use(step,'teaching.jsonl'))==sha(use(stage,'teaching.jsonl'))
        assert sha(use(adm,'samples.jsonl'))==sha(use(step,'samples.jsonl'))
    h=rows(use(adm,'samples.jsonl'))
    sensitivity={}
    for arm in pv['conditions']:
        subset=[z for z in h if z['arm']==arm];assert len(subset)==22
        sensitivity[arm]=dict(mastered=sum('掌握' in z['text'] for z in subset),
             no_word_math=sum(z['finished'] and '掌握' not in z['text'] for z in subset),
             assertion=sum(z['unsupported'] for z in subset),avg_chars=sum(len(z['text']) for z in subset)/22)
    changes=[]
    for ref in ('continue','neutral'):
        for z in h:
            if z['arm']!=ref:continue
            w=next(t for t in h if t['idx']==z['idx'] and t['arm']=='lesson')
            changes.append(dict(q=z['q'],idx=z['idx'],ref=ref,less_assertion=z['unsupported']-w['unsupported'],
                 more_joint=w['joint_ok']-z['joint_ok'],more_finished=w['finished']-z['finished'],
                 source=z['text'],lesson=w['text']))
    l1={}
    for arm in ('continue','neutral'):
        z=[r for r in changes if r['ref']==arm]
        l1[arm]={k:[r['q'] for r in z if sum(u[k] for u in z)-r[k]<=0] for k in ('less_assertion','more_joint')}
    for x in rows(use('deploy01','public.jsonl')):
        assert all(candidate[name] not in json.dumps(x,ensure_ascii=False) for name in ('lesson','neutral'))
    lines(out/'samples.jsonl',all0);lines(out/'changes.jsonl',changes)
    write(out/'report.json',dict(screen=stage,entry=adm,peers=other,lesson=report['plan'],n=len(all0),api=0,steps=0,
        sensitivity=sensitivity,leave_one_tie_or_worse=l1,deploy_without=140))
    print(len(all0),sensitivity,l1)
