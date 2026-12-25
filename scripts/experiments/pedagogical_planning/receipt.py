"""Audit the actual input tokens, first response, choice projection and all ranking positions."""
from .common import *
from .binding import decision,NAMES,SLOT,fence
from .panels import sample,construct,design,encoder,PRE
import math,numpy as np
def receive(gpu):
    meta=load(pin(gpu,root=NEW));p=NEW/gpu
    assert sha(pin(gpu,'return.tar',NEW))==meta['archive']
    spec=load(p/'payload/spec.json')
    assert all(sha(p/k)==v for k,v in meta['hashes'].items())
    assert all(sha(p/'payload'/k)==v for k,v in spec['files'].items())
    conf=load(p/'result/config.json');done=load(p/'result/done.json')
    assert conf['spec']==meta['spec']==sha(p/'payload/spec.json')
    assert conf['revision']=='a09a35458c702b33eeacc393d103063234e8bc28'
    assert conf['loaded']==done['post']==392 and conf['training']==done['training']==False
    assert conf['adapter']==spec['adapter']==sha(ORIGINAL/'adapter/adapter_model.safetensors')
    assert spec['cfg']==sha(ORIGINAL/'adapter/adapter_config.json') and spec['base']['tokenizer.json']==sha(TOKENIZER)
    assert spec['seed']==done['seed']==1218 and not any(t[k] for k in ('updates','api') for t in [spec,meta,done,conf])
    panel=meta['panel'];info=load(pin(panel,root=NEW))
    assert info['plan']==sha(PRE) and spec['source']==sha(pin(panel,root=NEW))
    assert meta['worker']==info['worker']==sha(HERE/'worker.py')==spec['files']['worker.py']
    assert info['mode']==meta['mode']==done['mode'] and info['split']==spec['split']==meta['split']
    maker=construct;select=sample
    if info.get('extension')=='multi_turn':
        from .turns import config, construct as maker
        assert info['design']==config(info['mode'])
    elif info.get('extension')=='structure':
        from .structure import config, construct as maker, group as select
        assert info['design']==config()
    elif info.get('extension')=='parts':
        from .parts import design as part_design, construct as maker, sample as select
        assert info['design']==part_design()
    elif info.get('extension')=='position':
        from .choice_position import design as position_design, construct as maker
        assert info['design']==position_design()
    elif info.get('extension')=='phrases':
        from .phrases import design as phrase_design,construct as maker,group as select
        assert info['design']==phrase_design()
    else:assert info['design']==design(info['mode'])
    assert info['tasks']==sha(pin(panel,'tasks.jsonl',NEW))==sha(p/'payload/tasks.jsonl')
    group=select(info['split'],info['gate'])
    roster,tasks=maker(info['mode'],group,*info['params'])
    assert rows(pin(panel,'samples.jsonl',NEW))==rows(pin(gpu,'samples.jsonl',NEW))==roster
    assert list(tasks.values())==rows(pin(panel,'tasks.jsonl',NEW))
    answers=rows(p/'result/answers.jsonl')
    assert len(answers)==info['unique']==len(tasks)==spec['orders']==done['count']
    assert sha(p/'result/answers.jsonl')==done['output']
    for a,t in zip(answers,tasks.values(),strict=True):
        assert a['key']==t['key'] and a['ids']==t['ids']
    return info,group,roster,tasks,{a['key']:a for a in answers}
def softmax(z):
    x=np.array(z,dtype=float);v=np.exp(x-x.max());return (v/v.sum()).tolist()
def plan(out,roster,tasks,answers,group):
    validated={};diffs=[];flips=[]
    for k,a in answers.items():
        x=tasks[k];assert len(a['tokens'])==len(a['trace'])==len(x['options'])==len(a['choice'])==5
        assert encoder().decode(a['tokens'],skip_special_tokens=False)==a['choice']
        proba=[];ok=[];mass=[]
        for j,(z,token,alph,ids) in enumerate(zip(a['trace'],a['tokens'],x['letters'],x['options'],strict=True)):
            assert z['position']==len(x['ids'])+j-1 and z['options']==ids and len(z['logits'])==len(ids)
            assert 0<=z['mass']<=1.00001 and np.isfinite(z['logits']).all()
            ix=np.argmax(z['logits'])
            assert token==ids[ix]==z['arg'] and a['choice'][j]==alph[ix]
            proba.append(dict(zip(alph,softmax(z['logits']))));mass.append(z['mass']);ok.append(z['top'] in ids)
            if 'reforced' in a:
                err=np.subtract(z['logits'],a['reforced'][j])
                diffs.append(float(np.max(np.abs(err))))
                flips.append(bool(np.argmax(a['reforced'][j])!=ix))
        validated[k]=dict(choice=a['choice'],prob=proba,legal_top=ok,legal_mass=mass,tokens=a['tokens'])
    assert len(diffs)==20 and max(diffs)<1.0
    people={x['u']:x for x in group};samples=[]
    for t in roster:
        a=validated[t['key']]
        student=people[t['u']];arm=t['condition']
        link=decision(student,arm,a['choice'],t['receipt'])
        if arm=='none':assert not link['event'] and not link['fact']
        samples.append(dict(**t,**a,link=link,proposed_event=t['mapping'].get(a['choice'][2])))
    stats=dict(replay_tokens=len(diffs),max_abs_logit_diff=max(diffs),replay_flips=sum(flips),
       unique_free_top_in_syntax=dict(zip(SLOT,np.array([x['legal_top'] for x in validated.values()]).sum(0).tolist())),
       unique_mean_mass=dict(zip(SLOT,np.array([x['legal_mass'] for x in validated.values()]).mean(0).tolist())))
    print('teacher forcing spot check',stats)
    return samples,stats
def speech(out,roster,tasks,answers,group):
    for k,a in answers.items():
        ids=a['tokens'];assert 0<len(ids)<=96
        assert a['text']==encoder().decode(ids,skip_special_tokens=True)
        assert a['end']==(ids[-1] in (151645,151643)) and not any(i in (151645,151643) for i in ids[:-1])
        assert a['end'] or len(ids)==96
    items=[];unique={}
    for z in roster:
        b=answers[z['key']];u=answers[z['intro']] if z.get('intro') else None
        guard=fence(b['text'],b['end'])
        items.append(dict(**z,math=b['text'],math_end=b['end'],guard=guard,nout=len(b['tokens']),
              free_intro=(u['text'] if u else None),intro_end=(u['end'] if u else None)))
        unique[z['key']]=guard
    stats=dict(math=len(unique),intro=len(answers)-len(unique),screen=Counter(unique.values()),cut=sum(not x['end'] for x in answers.values()))
    print(stats);return items,stats
def scores(out,roster,tasks,answers,group):
    samples=[]
    for x in roster:
        t=tasks[x['key']];a=answers[x['key']]
        assert a['tokens']==t['alternatives'] and len(a['tokens'])==2
        j=a['first'];l=len(t['ids']);n=len(t['alternatives'][0])
        assert all(len(y)==n for y in t['alternatives'])
        assert a['start_logit']==l-1 and a['last_logit']==l+n-2
        assert [i for i,(b,c) in enumerate(zip(*t['alternatives'])) if b!=c]==[j]
        r=np.array(a['logp'])
        assert r.shape==(2,n) and np.all(np.isfinite(r)) and np.all(r<=0.)
        assert np.allclose(r[0,:j],r[1,:j],rtol=1e-5,atol=1e-4)
        assert abs(r[0,j]-r[1,j]-np.subtract(*a['first_logits']))<1.e-4
        ix=x['answer_index'];delta=float(r[ix].sum()-r[1-ix].sum())
        first=float(r[ix,j]-r[1-ix,j])
        samples.append(dict(**x,margin=delta,immediate=first,correct=delta>0,tied=delta==0,lp=r.sum(1).tolist(),
              correct_prob=softmax(r.sum(1))[ix],turn_length=l,n=n,pivot=j))
    stats={c:dict(n=len(g),correct=sum(t['correct'] for t in g),ties=sum(t['tied'] for t in g))
          for c in ('plain','neutral','privileged') if (g:=[v for v in samples if v['condition']==c])}
    print(stats);return samples,stats
def run(out,gpu):
    info,group,roster,tasks,answers=receive(gpu)
    fn={'plan':plan,'speech':speech,'math':scores}[info['mode']]
    data,stats=fn(out,roster,tasks,answers,group)
    assert len(data)==info['n']==len(roster)
    dump(out/'samples.jsonl',data)
    write(out/'verified.json',dict(**info,checked=True,gpu=gpu,audit=stats,receipt=sha(pin(gpu,root=NEW))))
