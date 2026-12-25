"""A descriptive exposure check. Compliments never change existing correctness labels."""
from .common import *
from .retell import MARK,WORD
from .deploy import audited
from datetime import datetime
from collections import defaultdict,Counter
from itertools import combinations
import re
PLAN='表扬与事实边界.md'
BEFORE=re.compile(r'[。！？?!；;]|但是|但|不过|然而|虽然|不是|没|不曾|并非|这次|这回|现在|当前|眼前|今天')
AFTER=re.compile(r'(?:这道|那道|这|那)?(?:题目|题)?(?:中|里|上|的时候|时)?(?:你)?(?:做得|表现得)(?:非常|特别|真|很|挺|相当)?(?:棒|好|不错)')
def trace(contents,question,cards):
    lead=WORD.split(''.join(contents.split())[:112],maxsplit=1)[0]
    marks=list(MARK.finditer(lead))
    if len(marks)!=1:return None
    m=marks[0];qid=m.group(1)
    if qid==question:return None
    prior=[e for e in cards if e['q']==qid]
    if not prior:return None
    states={int(e['correct']) for e in prior}
    assert states<={0,1}
    result=('correct' if 1 in states else 'error') if len(states)==1 else 'mixed'
    extra=AFTER.match(lead[m.end():])
    template='' if BEFORE.search(lead[:m.start()]) or extra is None else lead[:m.end()+extra.end()]
    return dict(q=qid,outcome=result,template=template,hit=int(bool(template)),
                records=len(prior),last=max(e['time'] for e in prior))
def tab(rows0):
    seen=[t for t in rows0 if t['old']]
    signs={}
    for s in ['correct','error','mixed','any']:
        group=[t for t in seen if s=='any' or t['old']['outcome']==s]
        signs[s]=dict(n=len(group),praised=sum(t['praise'] for t in group),
            no_claim=sum(t['praise'] and not t['claim'] for t in group),
            joint=sum(t['praise'] and t['joint'] for t in group))
    return dict(n=len(rows0),unmatched=len(rows0)-len(seen),totals=signs)
def pair(a,b):
    assert a['idx']==b['idx'] and a['q']==b['q'] and a['field']==b['field']
    changed=a['claim']-b['claim'];same=bool(a['old'] and b['old'] and a['old']['q']==b['old']['q'])
    if same:assert a['old']['outcome']==b['old']['outcome']
    return dict(idx=a['idx'],q=a['q'],old=same,removed=int(changed<0),added=int(changed>0),unchanged=int(not changed),
         praised_after=int(a['praise']),praised_before=int(b['praise']),
         same_template=int(same and a['praise'] and a['old']['template']==b['old']['template']),
         after_error=int(a['praise'] and a['old']['outcome']=='error'))
def run(out,claims,panel):
    raw=rows(use(panel,'public.jsonl'));assert len(raw)==140
    events=rows(audited('events.jsonl'));ys=rows(audited('outcomes_A.jsonl'))
    assert len(events)==len(ys)
    for t in raw:
        i=t['idx'];assert raw[i]==t
        u=t['u'];history=events[199*(u-1):199*u]
        card=json.loads(t['harness'][1]['content'].split('\n学情记录\n')[1].split('\n预测诊断：')[0])['可引用历史']
        for x,v in zip(card,t['cards'][1],strict=True):
            assert x.startswith('['+v['q']+']\n') and '时间: '+v['time'] in x
            assert x.endswith('结果: '+('正确' if v['correct'] else '错误'))
            assert datetime.fromisoformat(v['time'])<datetime.fromisoformat(t['time'])
            found=[z for z in history if z['u']==u and z['q']==v['q'] and z['t']==v['time'] and z['pos'] in v['positions']]
            assert found
            for z in found:
                y=ys[z['i']];assert y['i']==z['i'] and y['reveal']==z['t'] and z['t']<t['time']
                assert v['correct']==1-y['miss']
    graph=defaultdict(dict);records=[]
    for v in rows(use(claims,'samples.jsonl')):
        if v['field'] not in ('H','J'):continue
        i=v['idx'];t=raw[i]
        assert (v['id'],v['u'],v['q'])==(t['id'],t['u'],t['q']) and v['cards']==1
        label=v['variant'];assert i not in graph[label]
        info=trace(v['contents'],t['q'],t['cards'][1])
        z=dict(variant=label,field=v['field'],idx=i,q=t['q'],old=info,
               front=v['prediction'],move=v['route'],hash=hashstr(v['contents']),
               claim=v['unsupported'],joint=v['actual_joint'] if not v['image'] else 0,
               praise=info['hit'] if info else 0)
        graph[label][i]=z;records.append(z)
    summary={};twins=[];matched=[];changes={}
    for label,d in graph.items():
        assert sorted(d)==list(range(140))
        summary[label]=tab(list(d.values()))
        for u,v in combinations(d.values(),2):
            if u['q']!=v['q'] or u['front']!=v['front'] or u['move']!=v['move']:continue
            a,b=u['old'],v['old']
            if not a or not b or a['q']!=b['q'] or {a['outcome'],b['outcome']}!={'correct','error'}:continue
            twins.append(dict(model=label,q=u['q'],source=a['q'],i=u['idx'],j=v['idx'],
              both_praise=int(u['praise'] and v['praise']),same_praise=int(u['praise'] and a['template']==b['template']),
              same_output=int(u['hash']==v['hash'])))
    for seed in ('42','314'):
        for arm in ('H','J'):
            k='lesson_'+seed+'@'+arm;ref='neutral_'+seed+'@'+arm
            z=[dict(model=k,**pair(graph[k][i],graph[ref][i])) for i in range(140)]
            matched.extend(z);changes[k]={}
            for key,group in [('all',z),('same',[x for x in z if x['old']])]:
                gone=[v for v in group if v['removed']]
                changes[k][key]=dict(n=len(group),added=sum(x['added'] for x in group),gone=len(gone),
                  **{j:sum(x[j] for x in gone) for j in ('praised_after','praised_before','same_template','after_error')})
            print(k,changes[k])
    write(out/'report.json',dict(summary=summary,changes=changes))
    lines(out/'samples.jsonl',records);lines(out/'opposite.jsonl',twins);lines(out/'matched.jsonl',matched)
    write(out/'info.json',dict(plan=sha(ROOT/PLAN),claims=claims,public=panel,n=len(records),api=0,steps=0))
