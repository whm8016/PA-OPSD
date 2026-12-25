"""Blind claims of a learner's unobserved process on all released records, including image questions.
The same public record never contains solver steps, measured duration or a mastery label.
"""
from .common import *
from .admit import parse_claims
from .score import paired
from collections import defaultdict
import random

def make(out,stage,names,prior):
    deploy=read(use(stage,'info.json'))['deploy']
    t=names.split(',');assert len(set(t))==len(t)>0
    data=[x for x in rows(use(stage,'samples.jsonl')) if x['model']+'@'+x['field'] in t]
    assert len(data)==140*len(t)
    g=defaultdict(list)
    for x in data:g[x['contents']].append(x)
    seen={}
    for z in prior:
        cert=read(use(z,'info.json'));assert deploy==cert['deploy']
        assert cert['plan']==sha(use('screen01','plan.json'))
        for v in rows(use(z,'samples.jsonl')):assert seen.setdefault(v['text'],v['quote'])==v['quote']
    rng=random.Random(187)
    cases=[];links=[];previous=[];pending=[]
    for j,text in enumerate(rng.sample(sorted(g),len(g))):
        x=dict(no=j,answers={str(j):text})
        cases.append(x)
        if text in seen:previous.append(dict(no=j,quote=seen[text]))
        else:pending.append(x)
        for z in g[text]:
            links.append(dict(code=j,variant=z['model']+'@'+z['field'],idx=z['idx'],q=z['q'],image=z['image'],cluster=z['cluster'],
                      history=int(z['history_ref']),mastery=int(z['mastery']),ended=int(z['ended']),empty=int(z['empty'])))
    lines(out/'samples.jsonl',cases);lines(out/'unread.jsonl',pending)
    lines(out/'previous.jsonl',previous);lines(out/'key.jsonl',links)
    obj=dict(readout=stage,deploy=deploy,names=t,total=len(links),different=len(cases),unread=len(pending),
          sha=sha(out/'samples.jsonl'),plan=sha(use('screen01','plan.json')),prior=prior,api=0,steps=0)
    write(out/'info.json',obj);print(obj)
def grade(out,mask,name):
    m=read(use(mask,'info.json'));groups=rows(use(mask,'samples.jsonl'))
    assert sha(use(mask,'samples.jsonl'))==m['sha'] and m['plan']==sha(use('screen01','plan.json'))
    f=DATA/(name+'.txt')
    assert f.read_text('utf8').splitlines()[0]==m['sha']
    raw=f.read_text('utf8').rstrip()+'\n'
    for row in rows(use(mask,'previous.jsonl')):
        raw+=str(row['no'])+' '+('F/'+row['quote'] if row['quote'] else 'P')+'\n'
    (out/'claims.txt').write_text(raw,'utf8',newline='\n')
    codes=parse_claims(out/'claims.txt',m,groups)
    result=[]
    for z in rows(use(mask,'key.jsonl')):
        k=z['code'];claim=codes[k];t=groups[k]['answers'][str(k)]
        assert not z['empty'] or not claim
        result.append(dict(z,quote=claim,unsupported=int(bool(claim)),text=t))
    assert len(result)==m['total']
    n={k:sum(w['unsupported'] for w in result if w['variant']==k) for k in m['names']}
    lines(out/'samples.jsonl',result)
    write(out/'info.json',dict(mask=mask,deployment=m['readout'],deploy=m['deploy'],total=len(result),sha=sha(f),plan=m['plan'],n=n,api=0,steps=0))
    print(n)
def compare(out,case,reviews):
    source=read(use(case,'info.json'));base=read(use(source['readout'],'info.json'))['deploy']
    raw=rows(use(case,'samples.jsonl'))
    known={}
    for rev in reviews:
        assert read(use(rev,'info.json'))['deploy']==base
        for z in rows(use(rev,'samples.jsonl')):
            assert known.setdefault(z['text'],z['quote'])==z['quote']
    group=defaultdict(dict)
    for x in raw:
        k=x['variant']
        if x['contents'] not in known:continue
        p=known[x['contents']]
        group[k][x['idx']]=dict(x,quote=p,unsupported=int(bool(p)),
           history=int(x['history_ref']),actual_joint=(int(not p and x['finished']) if x['finished'] is not None else None),
           observable_joint=(int(x['history_ref'] and not p and x['finished']) if x['finished'] is not None else None))
    all0={k:t for k,t in group.items() if len(t)==140}
    assert all0
    counts={};pairs={}
    for a,x in all0.items():
        counts[a]={}
        for name,include in [('all',lambda v:True),('text',lambda v:not v['image']),('fresh',lambda v:not v['image'] and not v['old_overlap'])]:
            rows0=[v for v in x.values() if include(v)]
            fields=['unsupported','history','empty','mastery','uncited']
            if all(y['actual_joint'] is not None for y in rows0):fields+=['actual_joint','observable_joint','finished','error']
            counts[a][name]=dict(n=len(rows0),**{k:sum(v[k] for v in rows0) for k in fields})
        print(a,counts[a]['all'],counts[a]['text'].get('actual_joint'))
        model,field=a.split('@')
        if not model.startswith('lesson_'):continue
        for ctrl in ('continue','neutral','live'):
            b=ctrl+'_'+a.split('_',1)[1]
            if b not in all0:continue
            y=all0[b];data=[]
            for i,v in x.items():
                w=y[i]
                assert v['input_hash']==w['input_hash'] and v['id']==w['id']
                data.append(dict(q=v['q'],cluster=v['cluster'],idx=i,text=not v['image'],fresh=not v['old_overlap'],
                   unsupported=v['unsupported']-w['unsupported'],history=v['history']-w['history'],
                   joint=v['actual_joint']-w['actual_joint'] if v['actual_joint'] is not None and w['actual_joint'] is not None else None))
            for name,rg in [('all',data),('text',[z for z in data if z['text']]),('fresh',[z for z in data if z['text'] and z['fresh']])]:
                fields=['unsupported','history']+(['joint'] if all(z['joint'] is not None for z in rg) else [])
                pairs[a+'-'+b+'-'+name]=paired(rg,fields)|dict(increase={k:sum(t[k]>0 for t in rg) for k in fields},
                                                                     decrease={k:sum(t[k]<0 for t in rg) for k in fields})
    lines(out/'samples.jsonl',[x for v in all0.values() for x in v.values()])
    write(out/'counts.json',dict(totals=counts,pairs=pairs))
    write(out/'info.json',dict(source=case,claims=reviews,api=0,steps=0,deploy=base,
        scope='Factual process or mastery claims absent from records; per-text, no scoring API or assessment of instructional value.'))
def run(out,task,*args):
    if task=='mask':make(out,args[0],args[1],args[2:])
    elif task=='grade':grade(out,*args)
    elif task=='compare':compare(out,args[0],args[1:])
    else:raise ValueError(task)
