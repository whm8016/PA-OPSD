"""Public-only paired deployment on retrieved records. Gold, labels and conditional selection stay local."""
from collections import Counter
from .io import read,rows,sha,write,lines,use
from .stream import full_data
from .coach import render,Tokenizer,TOKEN
from .panel import body,KINDS
from .separate import action
from . import ROOT,DIR
ARMS=dict(original='rule.by.original',variety='rule.by.variety',rule='rule.by.rule',dual='rule.by.rule.tags')
PLAN='检索接入模型约定.md'

def run(out,panel,checks,ordinary):
    control=read(use(ordinary,'checks.json'))
    assert control['source']==panel and control['mode']=='external'
    already={(t['i'],t['order']):t for t in rows(use(ordinary,'samples.jsonl'))}
    chosen={e['i']:e for e in rows(use(checks,'samples.jsonl'))}
    cases=[e for e in rows(use(panel,'samples.jsonl')) if e['u']>420]
    assert len(chosen)==len(cases)==208
    bank={e['q']:e for e in rows(use(panel,'math.jsonl')) if e['held']}
    ev,y,people,it,_=full_data(True)
    accepted=[];plan=[];tasks=[]
    tok=Tokenizer.from_file(str(TOKEN))
    for e in cases:
        i=e['i'];d=chosen[i]
        methods={k:d['choices'][t]['ids'] for k,t in ARMS.items()}
        assert methods['original']==e['old']
        mapping={};unique={}
        if any(x!=e['old'] for x in methods.values()):
            for key,ids in methods.items():
                pair=tuple(ids)
                if pair not in unique:
                    assert all(ev[j]['u']==e['u'] and ev[j]['t']<e['t'] for j in ids)
                    qs=[e['q']]+[ev[j]['q'] for j in ids]
                    assert len({bank[q]['cluster'] for q in qs})==3
                    truth=[str(KINDS[bank[q]['operation']]) for q in qs]
                    z=[y[j] for j in ids]
                    ref=action(truth[0],truth[1:],z)
                    assert d['choices'][ARMS[key]]['outputs']['oracle']==ref
                    ix=len(accepted)
                    raw={k:e[k] for k in ('part','current','cluster','u','q','t')}
                    obj=dict(raw,i=ix,parent=i,qs=qs,old=ids,text=[body(it[q]['body']) for q in qs],correct=z,code=ref)
                    accepted.append(obj);unique[pair]=ix
                    for rev in (0,1):
                        a=render(tok,obj,rev,'public')
                        assert set(a)=={'i','order','arm','ids','chat'} and '经过核对' not in str(a)
                        if key=='original':
                            assert dict(a,i=i)==already[i,rev] and obj['code']==e['code']
                        tasks.append(a)
                mapping[key]=unique[pair]
        plan.append(dict(i=i,changed={k:v!=e['old'] for k,v in methods.items()},tasks=mapping))
    diff={k:sum(e['changed'][k] for e in plan) for k in ARMS}
    assert diff=={'original':0,'variety':45,'rule':22,'dual':16} and len(tasks)==2*len(accepted)
    lines(out/'assignments.jsonl',plan);lines(out/'cases.jsonl',accepted)
    lines(out/'samples.jsonl',tasks)
    data=dict(mode='replacement',n=len(tasks),examples=len(accepted),kinds=Counter(x['arm'] for x in tasks),source=panel,
        prompt=sha(DIR/'coach.py'),sha=sha(use(panel,'samples.jsonl')),plan=sha(ROOT/PLAN),retrieval=checks,public=ordinary,
        affected=sum(bool(r['tasks']) for r in plan),changes=diff,maxlen=max(len(r['ids']) for r in tasks),api=0)
    write(out/'checks.json',data)
    print(data)
