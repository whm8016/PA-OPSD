"""A single, explicitly authorized budget. Offline binding and fixtures only."""
from .common import *
from . import content_deck as deck
from ..longtutor_reeval import judge_provider
from unittest.mock import patch
from types import SimpleNamespace as NS
from collections import Counter
import random
PLAN='本路评分约定.md'
PLAN_HASH='cb02af8d28e8bd0cfb3665027fb1e3f88195b35d567288ea480cf534757c74a9'
PRIOR='ecd57772577a241a113ef52668c7a53be05ba739036e8a157b9bce24d30ec2da'
PROVIDER='835f90f8d9d7c17629614315952b02a3e76be15a10a0df6680e42b4fb73cb71f'
MODELS=tuple(a+'_42@J' for a in ('ce','fixed','live','continue','neutral','lesson'))
TAKE={'text_unseen':9,'text_seen':8,'image':11}
KEYS=('history_score','strategy_score','coherence_score','comprehension_score','overall_score')
CAP=168
def choose(us):
    people={t['idx']:dict(index=t['idx'],q=t['q'],id=t['id'],cluster=t['cluster'],
            stratum='image' if t['image'] else 'text_seen' if t['old_overlap'] else 'text_unseen',
            rank=hashstr('opd3/1218/'+t['id'])) for t in us}
    assert len(people)==len({z['id'] for z in people.values()})==len(us)==140
    assert Counter(x['stratum'] for x in people.values())=={'text_unseen':47,'text_seen':39,'image':54}
    selected={}
    for group,n in TAKE.items():
        sub=sorted((v for v in people.values() if v['stratum']==group),key=lambda v:v['rank'])
        selected.update({v['index']:v for v in sub[:n]})
    assert len(selected)==28
    return selected
def verify_provider():
    g=judge_provider.PROVIDERS['bupt']
    assert sha(Path(judge_provider.__file__))==PROVIDER and (g.url,g.model)==(deck.GATEWAY,deck.MODEL)
    return g
def materialize():
    assert sha(ROOT/PLAN)==PLAN_HASH and sha(use('localfee02','plan.json'))==PRIOR
    prev=read(use('localfee02','plan.json'))
    assert prev['tutor']=='official02' and prev['model']==deck.MODEL and prev['gateway']==deck.GATEWAY
    assert prev['upstream']==deck.UPSTREAM and prev['api']==0
    keys=use('localfee02','samples.jsonl');jobs=use('localfee02','jobs.jsonl')
    assert sha(keys)==prev['links'] and sha(jobs)==prev['jobs']
    orig={x['key']:x for x in rows(jobs)}
    raw=rows(use('read02','samples.jsonl'))
    people=choose([v for v in raw if v['model']=='live_42' and v['field']=='J'])
    sc,refs=deck.source();verify_provider()
    public={(t['model']+'@'+t['field'],t['idx']):t for t in raw}
    official={}
    for model in MODELS:
        f=use('official02',model+'.jsonl')
        assert sha(f)==prev['outputs'][model]
        official[model]=rows(f)
    links=[];queue={};prefix={}
    for x in rows(keys):
        model=x['model'];i=x['index']
        if model not in MODELS or i not in people:continue
        t=people[i];job=orig[x['key']];content=official[model][i];gold=refs[i];msg=public[model,i]
        assert i==job['index']==msg['idx']
        assert t['id']==x['id']==content['_key']==gold['_key']==msg['id']==job['id']
        assert t['cluster']==x['cluster']==msg['cluster'] and t['q']==x['q']==msg['q']
        assert content['content']==msg['contents'] and content['diagnosis']==msg['prediction']
        metadata={k:v for k,v in content.items() if k!='content'}
        assert prefix.setdefault(i,(msg['input_hash'],metadata))==(msg['input_hash'],metadata)
        a=sc._norm_text(content['content']);b=sc._norm_text(gold['content'])
        assert job['prediction']==a and hashstr(b)==job['reference_sha']
        req=deck.bind(sc,a,b)
        assert x['request']==req==job['request'] and x['empty']==(not a)
        if req is not None:
            pair=dict(request=req,pred=a,gold=b)
            assert queue.setdefault(req,pair)==pair
        links.append(dict(**t,model=model,request=req,empty=not a,input_hash=msg['input_hash']))
    assert len(links)==len(set((t['index'],t['model']) for t in links))==CAP
    assert set(x['model'] for x in links)==set(MODELS)
    assert 0<len(queue)<=CAP
    tasks=list(queue.values());random.Random(1218).shuffle(tasks)
    tasks=[dict(slot=i,**t) for i,t in enumerate(tasks,1)]
    return sc,links,tasks

def grade(sc,job,transport):
    from openai_helper import __name__ as key
    import sys
    n=0
    def checked(**kw):
        nonlocal n
        n+=1
        assert n==1 and kw['model']==deck.MODEL and kw['temperature']==0 and kw['max_completion_tokens']==2500
        assert set(kw)=={'model','temperature','messages','max_completion_tokens','response_format'}
        assert kw['response_format']=={'type':'json_object'}
        assert deck.digest(kw['messages'])==job['request']
        sys_msg,user=kw['messages']
        assert sys_msg['role']=='system' and sys_msg['content'].startswith('You are a strict educational content evaluator.')
        assert user==dict(role='user',content='GOLD:\n'+job['gold']+'\n\nMODEL:\n'+job['pred']+'\n')
        kw['max_tokens']=kw.pop('max_completion_tokens')
        kw['thinking']={'type':'disabled'}
        return transport(job,kw)
    client=NS(chat=NS(completions=NS(create=checked)))
    with patch.object(sys.modules[key],'_get_openai_client',lambda *a,**k:client):
        scores,reason,err=sc._grade_content_with_gpt(sc.GradeConfig(deck.MODEL,0,2500,1,False),job['pred'],job['gold'])
    assert n==int(bool(job['pred']))
    return scores,reason,err
def fixture(job,kw):
    assert kw['max_tokens']==2500 and kw['thinking']=={'type':'disabled'}
    text=json.dumps(dict(zip(KEYS,range(1,6)))|{'reason':'local parser check'})
    return NS(choices=[NS(message=NS(content=text))])
def run(out):
    import socket
    with patch.object(socket.socket,'connect',side_effect=AssertionError('offline only')):
        sc,links,tasks=materialize()
        for j in tasks:
            assert grade(sc,j,fixture)==(dict(zip(KEYS,range(1,6))),'local parser check',None)
        empty,reason,err=grade(sc,dict(pred='',gold='reference'),fixture)
        assert set(empty.values())=={1} and reason and err is None
    lines(out/'samples.jsonl',links);lines(out/'jobs.jsonl',tasks)
    students={t['index']:t for t in links}
    perms=dict(scope='third branch only, dev J, seed 42, 28 people, 6 arms, one authorization for all attempts',
         model=deck.MODEL,gateway=deck.GATEWAY,condition='J',seed=42,keys=list(KEYS),cap=CAP,planned=len(tasks),
         retries=0,people=len(students),questions=len({t['q'] for t in links}),clusters=len({t['cluster'] for t in links}),
         empty=sum(v['empty'] for v in links),models=list(MODELS),take=TAKE,plan=PLAN_HASH,prior=PRIOR,
         jobs=sha(out/'jobs.jsonl'),links=sha(out/'samples.jsonl'),api=0,steps=0,provider=PROVIDER,
         grader=deck.GRADER,helper=deck.HELPER,upstream=deck.UPSTREAM,reference=deck.REFERENCE,
         code={f:sha(out/'code'/f) for f in ('budget.py','content_deck.py','judge_live.py')})
    write(out/'authorization.json',perms)
    print('people',len(students),'questions',perms['questions'],'clusters',perms['clusters'],'links',len(links),
          'by stratum',Counter(t['stratum'] for t in students.values()),'unique nonempty',len(tasks),'API 0')
