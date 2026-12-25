"""Inventory the teacher's actual preparation notes by learner and by current question."""
from . import R,read,rows,dump,lines,sha,card,qid,prompt
from .plan import verify,DATA,AUD
from collections import Counter,defaultdict
import re,sys,copy

def inspect_pair(x):
    p,t=x['public'],x['teacher']
    assert len(p)==len(t)==2 and t[0]==p[0] and p[0]['role']=='system'
    assert t[1]['role']==p[1]['role']=='user' and t[1]['content'].startswith(p[1]['content'])
    extra=t[1]['content'][len(p[1]['content']):].strip().splitlines()
    assert extra[0]=='教师备课（不照抄）' and extra[1].startswith('数学切入点：') and extra[-3]=='可参考的引导问题（只供备课）'
    assert len(extra[-2])>4 and extra[-1].startswith('请按给定学情和指定策略写给学生。历史事实只以学情记录为准。')
    h=card(x)['可引用历史']
    earlier={s.splitlines()[0].strip('[]') for s in h if s.endswith('正确')}
    ids=lambda s:set(re.findall(r'\[(\d+)\]',s))
    assert ids(extra[-1])==earlier and ('没有可核实的异题成功记录' in extra[-1])==bool(not earlier)
    link=extra[2:-3]
    if not link:mode='none'
    elif len(link)==1:
        assert link[0].startswith('数学联系：')
        mode='relation'
    else:
        assert len(link)==3 and [s.split('：',1)[0] for s in link]==['证据','联系','引导']
        assert len(ids(link[0]))==1 and ids(link[0])<=earlier
        mode='specific'
    assert all(ids(k)<=earlier for k in extra) and '不显示编号' in extra[-1]
    msg=copy.deepcopy(t);msg[1]['content']+=x['extra']
    assert bool(x['extra'])==(x['kind']!='X')
    assert '旧稿复核' not in t[1]['content'] and '教师备课' not in p[1]['content']
    return dict(row=x['i']+1,q=qid(x),kind=x['kind'],mode=mode,tip=extra[1],link=link,
        question=extra[-2],whitelist=sorted(earlier),events=len(h),student=len(prompt(p)),
        prep=len(prompt(t)),feedback=len(prompt(msg)),add=x['extra'])

def summary(data):
    by=defaultdict(list)
    for x in data:by[x['q']].append(x)
    multi={k:v for k,v in by.items() if len(v)>1}
    same=lambda key:[k for k,v in multi.items() if all(t[key]==v[0][key] for t in v)]
    return dict(n=len(data),questions=len(by),mode=dict(Counter(x['mode'] for x in data)),
        success=dict(Counter(str(len(x['whitelist'])) for x in data)),
        notes=sum(bool(x['add']) for x in data),repeated=len(multi),
        repeated_people=sum(len(v) for v in multi.values()),
        same_tip=len(same('tip')),same_question=len(same('question')),same_link=len(same('link')),
        different_question=[q for q in multi if q not in same('question')],
        unique_tip=len({x['tip'] for x in data}),unique_question=len({x['question'] for x in data}),
        explicit=[x['row'] for x in data if x['mode']=='specific'],
        none=[x['row'] for x in data if not x['whitelist']])

def scan(tag):
    plan=verify();assert 'revision' in plan
    result=[]
    for i,(x,m) in enumerate(zip(rows(DATA/'fit.jsonl'),rows(AUD/'materials.jsonl'),strict=True)):
        assert x['i']==i and x['id']==m['id'] and x['public']==m['public'] and x['teacher']==m['teacher']
        assert x['extra']==m['teacher_feedback'] and m['q']==qid(x)
        result.append(inspect_pair(x))
    assert len(result)==128 and sum(bool(t['add']) for t in result)==29
    folder=R/tag;folder.mkdir();lines(folder/'rows.jsonl',result)
    s={k:summary([x for x in result if x['kind'] in kinds]) for k,kinds in [
        ('all','XHME'),('active','HME'),('fallback','X')]}
    dump(folder/'verified.json',dict(plan=sha(R/'plan.json'),script=sha(__file__),api=0,
        rows=sha(folder/'rows.jsonl'),summary=s))
    print(s)

def confirm(tag,out):
    verify();p=R/tag;before=read(p/'verified.json')
    assert before['plan']==sha(R/'plan.json') and before['script']==sha(__file__)
    assert before['rows']==sha(p/'rows.jsonl')
    receipt=R/'full_check01/verified.json';check=read(receipt)
    ledger=rows(p/'rows.jsonl')
    results={}
    for k in ['b2','b4','b5','b6']:
        d=R/check['runs'][k]
        assert sha(d/'verified.json')==check['artifacts'][k]
        f=d/'result/rollouts.jsonl'
        assert sha(f)==read(d/'verified.json')['artifacts'][f.name]
        n=0
        for r,x,a in zip(rows(f),rows(DATA/'fit.jsonl'),ledger,strict=True):
            assert x['id']==r['id'] and r['i']==x['i']==a['row']-1
            assert r['prompt']==prompt(x['public']) and len(r['prompt'])==a['student']
            t=copy.deepcopy(x['teacher'])
            if k in ('b5','b6'):t[1]['content']+=x['extra']
            assert r['teacher']==prompt(t)
            assert len(r['teacher'])==a['feedback' if k in ('b5','b6') else 'prep']
            n+=r['extra']
        results[k]=n
    assert results==dict(b2=0,b4=0,b5=29,b6=29)
    (R/out).mkdir();dump(R/out/'verified.json',dict(api=0,data=sha(p/'verified.json'),check=sha(receipt),results=results))
    print(results)
if __name__=='__main__':{'scan':scan,'confirm':confirm}[sys.argv[1]](*sys.argv[2:])
