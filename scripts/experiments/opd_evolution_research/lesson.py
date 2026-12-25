"""Compile one evidence-backed lesson. The validation task does not include outcomes or answer keys."""
from .common import *
from .opening import context
from .conditions import GUARD
from .partition import keys
from itertools import combinations
import csv,re
def extend(teacher,text):
    sys,user=teacher['messages']
    v=[sys,dict(user,content=user['content']+'\n'+text)]
    t=prompt(v);assert len(t)+224<4096
    assert GUARD in user['content'] and text not in user['content']
    return dict(messages=v,ids=t)
def trio(x,exp):
    k=x['prompts']['M']
    reform={a:extend(k,exp[a]) for a in ['neutral','lesson']}
    assert len(reform['neutral']['ids'])==len(reform['lesson']['ids'])
    assert all(v['messages'][1]['content'].startswith(k['messages'][1]['content']+'\n') for v in reform.values())
    return {'continue':k,**reform}
def split_check(cases,roles):
    tags=BASE/'step_state_20261218_r1'
    bank={x['q']:x for d in ['inventory01','replica01'] for x in rows(seal(tags/d/'items.jsonl'))}
    def overlap(st):
        return set((a,bank[q][a]) for q in st for a in ('q','template','cluster'))
    def subset(section):
        people=[cases[i] for i in roles[section]]
        return {x['id'].split('||')[0] for x in people},overlap([q for x in people for q in keys(x)])
    held=rows(seal(tags/'replica01/samples.jsonl'))
    groups=[subset('fit'),subset('validation'),({x['id'].split('||')[0] for x in held},overlap([x['current'] for x in held]))]
    for (a,b),(c,d) in combinations(groups,2):assert not a&c and not b&d
    return [dict(learners=len(a),keys=len(b)) for a,b in groups]
def run(out,source,experience):
    data=read(use(source,'info.json'));mask=read(use(data['mask'],'info.json'))
    first=data['source'];assert mask['stage']==first
    a=read(use(first,'verified.json'))
    assert a['ok'] and a['phase']=='first' and a['seed']=='42' and a['mode']=='formal'
    assert a['teacher_mode']=='joint'
    roles=read(use(mask['roles'],'info.json'))
    cfg=read(use(a['freeze'],'ready.json'))
    base={x['idx']:x for x in rows(use(cfg['stage'],'tasks.jsonl'))}
    assert sorted(base)==roles['fit']
    exp_file=DATA/(experience+'.json')
    plan=read(exp_file)
    assert plan['sha']==sha(use(source,'samples.jsonl')) and plan['source']==source
    assert encode('\n'+plan['neutral'])!=encode('\n'+plan['lesson'])
    assert len(encode('\n'+plan['neutral']))==len(encode('\n'+plan['lesson']))
    # No IDs, question-specific quantities, diagnosis or inserted special tokens.
    assert all(12<len(t)<200 and not re.search(r'\d|[\[\]<>]|诊断|[A-Za-z]',t) for t in [plan['lesson'],plan['neutral']])
    traindata={x['idx']:x for x in rows(use(source,'samples.jsonl'))}
    assert sorted(traindata)==roles['fit']
    refs=[]
    for k in ('failure','success'):
        assert len(plan[k])>=1
        for z in plan[k]:
            r=traindata[z['idx']]
            assert z['example'] and z['example'] in r['text'] and r['label']=='live_42'
            refs.append(dict(side=k,example=z['example'],why=z['why'],idx=r['idx'],q=r['q'],u=r['u'],full=r['text'],math=r['tag']))
    assert len(set(x['idx'] for x in refs))==len(refs)
    cases={x['idx']:x for x in rows(use(mask['bank'],'observations.jsonl'))}
    groups=split_check(cases,roles);assert [x['learners'] for x in groups]==[32,22,280]
    tasks=[];teaching=[]
    for i in roles['fit']:
        x=context(cases[i])
        assert x['prompts']['M']==base[i]['teacher'] and x['prompts']['P']==base[i]['public']
        teaching.append(dict(idx=i,teachers=trio(x,plan)))
    for i in roles['validation']:
        x=context(cases[i]);x['prompts']=trio(x,plan)
        tasks.append(x)
    tasks.sort(key=lambda x:-len(x['prompts']['lesson']['ids']))
    assert len(tasks)==22 and len(teaching)==32
    lines(out/'tasks.jsonl',tasks);lines(out/'teaching.jsonl',teaching);lines(out/'source.jsonl',refs)
    lines(out/'samples.jsonl',[dict(idx=t['idx'],u=t['u'],q=t['q'],size={a:len(v['ids']) for a,v in t['prompts'].items()}) for t in tasks])
    (out/'plan.json').write_bytes(exp_file.read_bytes())
    info=dict(source=source,first=first,seed=a['seed'],teacher_mode=a['teacher_mode'],freeze=a['freeze'],gate=a['gate'],groups=groups,
        bank=mask['bank'],roles=mask['roles'],plan=sha(exp_file),scope='screen',batch=8,length=224,penalty=1.,
        conditions=['continue','neutral','lesson'],planned_updates=0,api=0,extra=len(encode('\n'+plan['lesson'])))
    write(out/'info.json',info)
    print(info)
