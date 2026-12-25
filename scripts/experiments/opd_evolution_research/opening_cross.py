"""Crossover within each person, exposing the choices without an oracle selector."""
from .common import *
from .score import paired
from collections import defaultdict,Counter
import re
BASIC=('unsupported','history','stop_question','mentions','empty','cap','size')
TEXT=('finished','generic','error','uncertain','answer','joint','joint_question','math_question')
def flags(v):
    s=v['contents']
    end=bool(v['ended'] and len(re.findall(r'[?？]',s))==1 and s.rstrip().endswith(('?','？')))
    k=dict(unsupported=v['unsupported'],history=v['history'],stop_question=int(end),
        mentions=int(v['bracket']),empty=int(v['empty']),cap=int(not v['ended']),size=v['size'])
    assert not end or v['one_q']
    if not v['image']:
        assert v['tag'] and v['actual_joint']==v['finished']*(1-v['unsupported'])
        k.update(finished=v['finished'],generic=int(v['tag'][0]=='O'),error=v['error'],
           joint=v['actual_joint'],uncertain=v['uncertain'],answer=v['answer'],
           math_question=v['finished']*int(end),joint_question=v['actual_joint']*int(end))
    return k

def pick(items,k,f):
    out=Counter()
    for t in items:
        a,b=t['methods']['A'][k],t['methods']['B'][k]
        g=t['choices'][f]
        assert g in ('A','B') and t['methods'][f][k]==t['methods'][g][k]
        if a==b:
            out['both' if a else 'neither']+=1
        else:
            out['only_A' if a else 'only_B']+=1
            out['selected' if t['methods'][g][k] else 'missed']+=1
    assert out['only_A']+out['only_B']==out['selected']+out['missed']
    assert out['both']+out['selected']==sum(t['methods'][f][k] for t in items)
    return {x:out[x] for x in ('both','neither','only_A','only_B','selected','missed')}

def counts(items,f,keys):
    return dict(n=len(items),**{k:sum(t['methods'][f][k] for t in items) for k in keys})
def compare(items,a,b,keys):
    diffs=[dict(q=t['q'],cluster=t['cluster'],**{k:t['methods'][a][k]-t['methods'][b][k] for k in keys}) for t in items]
    return dict(**paired(diffs,keys),changed=sum(t['routes'][a]!=t['routes'][b] for t in items),
       gain={k:sum(t[k]>0 for t in diffs) for k in keys},loss={k:sum(t[k]<0 for t in diffs) for k in keys})

def cross(v,sel):
    assert {x['q'] for x in v.values()}=={sel['q']}
    assert {x['idx'] for x in v.values()}=={sel['idx']}
    assert len({(x['id'],x['prediction'],x['cluster'],x['image'],x['old_overlap']) for x in v.values()})==1
    choices=sel['aliases'];assert set(choices)==set('JDT')
    routes=dict(**choices,A='A',B='B',H='H',X='B' if choices['J']=='A' else 'A')
    assert len({v[x]['input_hash'] for x in 'HAB'})==3
    for f,g in routes.items():
        assert all(v[f][k]==v[g][k] for k in ('contents','input_hash','ended','tag','quote'))
        assert v[f]['route']==(g if f!='X' else 'X')
    z={k:v['J'][k] for k in ('idx','u','q','cluster','image','old_overlap','model')}
    return dict(**z,choices=choices,routes=routes,methods={f:flags(x) for f,x in v.items()})

def run(out,src,panel):
    raw={t['idx']:t for t in rows(use(panel,'public.jsonl'))}
    docs=defaultdict(lambda:defaultdict(dict))
    for t in rows(use(src,'samples.jsonl')):
        if t['field'] not in 'HJTDABX':continue
        d=docs[t['model']][t['idx']]
        assert t['field'] not in d
        d[t['field']]=t
    allrows=[];stats={};effects={}
    for m,v in docs.items():
        if not any('X' in t for t in v.values()):continue
        allv=[cross(v[i],raw[i]) for i in range(140)]
        assert sum(t['choices']['J']!=t['choices']['T'] for t in allv)==21
        assert sum(t['choices']['J']!=t['choices']['D'] for t in allv)==28
        allrows+=allv
        stats[m]={};effects[m]={}
        text=[t for t in allv if not t['image']]
        fresh=[t for t in text if not t['old_overlap']]
        assert (len(text),len(fresh))==(86,47)
        for name,items in [('all',allv),('text',text),('fresh',fresh)]:
            keys=BASIC if name=='all' else BASIC+TEXT
            report=stats[m][name]={'counts':{k:counts(items,k,keys) for k in 'HJABTDX'}}
            report['strata']={r:{k:counts([t for t in items if t['choices']['J']==r],k,keys) for k in 'HJAB'} for r in 'AB'}
            report['switch']={x:{k:pick(items,k,x) for k in (('stop_question','history') if name=='all' else ('finished','joint','math_question','joint_question'))} for x in 'JTD'}
            effects[m][name]={a+b:compare(items,a,b,keys) for a,b in ('JH','JA','JB','JT','JD','AB','AH','BH')}
        print(m,[stats[m]['text']['counts'][x]['joint'] for x in 'HJABTD'])
    assert set(stats)=={'origin','live_42','lesson_42','base','ce_42','fixed_42'}
    write(out/'summary.json',stats);write(out/'effects.json',effects)
    lines(out/'samples.jsonl',allrows)
    write(out/'info.json',dict(inputs=src,panel=panel,models=list(stats),rows=len(allrows),
        plan=sha(ROOT/'开场交叉补充.md'),api=0,steps=0))
