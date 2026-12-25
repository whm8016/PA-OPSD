"""Check archived request/response joins before assembling any labels. Local only."""
import re,sys,json,copy
from collections import Counter
from . import *
from ..expert21.pack import material,verify_calls
from ..dk_teacher128.inputs import get
from ..grounded42.targets import guides,reviews,transform
from ..grounded42 import inputs
from ..main24.boundary import cohorts,classify
from ..dk_teacher128.teacher import critic

def counts(it):return dict(Counter(it))
def cliptext(s):return s.replace(' ','').replace('\n','')
def source(i,x,draft,kind):
    found=[]
    for folder in [kind,kind+'_retry']:
        root=DK/folder
        out=root/f'{i:03}.json'
        if not out.exists():continue
        claim=out.with_suffix('.claim')
        c=read(claim)
        assert c['i']==i and c['model']==MODEL and c['endpoint']==ENDPOINT
        jobs=root/'jobs.json'
        assert sha(jobs)==c['jobs']
        msg=x['public'] if kind=='demo' else critic(x,draft['content'])
        assert read(jobs)[i]==msg
        assert read(out)['model']==MODEL
        if folder!=kind:assert (DK/kind/f'{i:03}.error').exists()
        found.append(dict(file=rel(out),sha=sha(out),claim=sha(claim),jobs=sha(jobs)))
    assert len(found)==1,(i,kind)
    return found[0]

def audit(tag):
    assert __debug__ and re.fullmatch('audit[0-9]{2}',tag)
    dest=R/tag;dest.mkdir()
    assert sha(REPORT)==PINS[REPORT]
    data=material(); events=verify_calls()
    original,demos,dev=inputs()
    legacy,streams=cohorts()
    overlap=classify(dev,legacy)
    assert len(data)==len(events)==128 and len(dev)==140
    cleaned=rows(DK/'dev.jsonl')
    assert cleaned==rows(DK.parent/'paper21_20261220_r1/first_fit01/payload/dev.jsonl')
    assert [i for i,(a,b) in enumerate(zip(cleaned,dev,strict=True)) if a!=b]==[45,135]
    for a,b in zip(cleaned,dev,strict=True):
        keep=card(b)
        keep['可引用历史']=[h for h in keep['可引用历史'] if not h.startswith('['+qid(b)+']')]
        assert a['id']==b['id'] and a['prediction']==b['prediction'] and card(a)==keep
        assert header(a)==header(b)
    dev=cleaned
    demo=rows(DK/'demo_source.jsonl'); audited=rows(EXP/'audit01/read.jsonl')
    pack=rows(EXP/'pack01/index.jsonl')
    src=read(EXP/'audit01/verified.json')
    assert sha(EXP/'audit01/read.jsonl')==src['read_sha'] and src['calls']==128
    assert sha(DK/'draft01/result/draft.jsonl')==read(DK/'draft01/verified.json')['sha']
    assert rows(DK/'draft01/result/draft.jsonl')==rows(DK/'draft.jsonl')
    assert [z['id'] for z in dev]==read(PANEL)['dev'] or set(z['id'] for z in dev)==set(read(PANEL)['dev'])
    recheck=rows(REV/'targets/review.jsonl')
    rules=guides(); rv=reviews(); dc=table('demo.tsv'); cc=table('correct.tsv')
    assert set(dc)==set(range(128)) and set(cc)=={v['i'] for v in audited if v['v']}
    output=[]
    for i,((x,d,n,y),(task,v,proof),u,o,r,m,ref) in enumerate(zip(data,events,audited,pack,recheck,demo,demos,strict=True)):
        assert i==o['i']==u['i']==m['i']==task['i']==r['i']-1
        assert x['id']==task['id']==m['id']==o['id']==u['id']==r['id']==ref['id']
        assert x['public']==ref['public'] and x['teacher']==ref['teacher']
        assert y['content']==ref['content']==r['old'] and y['content']==(m['text'] if m['used'] else x['content'])
        assert v==u['v'] and all(proof[k]==u[k] for k in proof)
        assert ''.join(k['text'] for k in task['parts'])==d['content'][4:]
        assert task['messages'][1]['content'].startswith(x['public'][1]['content'].removesuffix('请直接写教学反馈。'))
        assert get('demo',i)==(m['text'],m['reason'])
        assert get('review',i)==(n['text'],n['reason'])
        assert m['used']==(m['reason']=='stop' and bool(m['text']))
        assert y['content']==(m['text'] if m['used'] else x['content'])
        assert transform(i+1,ref,rv[i+1],rules[qid(x)])==r
        decision,topic,note=dc[i]
        assert decision in ('D','R') and (topic=='回退')==(not m['used'])
        assert decision!='D' or m['used']
        choice,reason,*fields=cc.get(i,['X',proof['reason']])
        assert choice in ('H','M','E','X') and len(fields)==(0 if choice=='X' else 2)
        fix=None
        if choice!='X':
            assert v and v['bound'] and v['kind']=='修改'
            part=task['parts'][v['at']-1]
            assert v['quote'] in part['text'] and part['k']==u['cut']
            prefix=d['tokens'][:part['k']]
            pre=d['content'][:part['start']]
            assert engine().decode(prefix,skip_special_tokens=False)==pre
            neg=part['text'].strip()
            first=v['first']
            if i==23:first=first[first.index('现在请你'):]
            assert first and first in v['first'] and first not in neg
            assert not re.search(r'\[\d+\]|题号|<\|',first)
            fix=dict(prefix=prefix,pre=pre,step=v['at'],quote=v['quote'],negative=neg,
               first=first,raw_first=v['first'],rest=v['rest'],raw_why=v['why'],
               reason=fields[0],fact=fields[1],why_review='discard_false_21' if i==71 else 'reviewed_paraphrase',
               olddecision=o['decision'],kind=choice)
        z=dict(i=i,id=x['id'],qid=qid(x),image='image_' in header(x),demo_valid=m['used'],demo_response=m['reason'],
          raw_demo=m['text'],legacy_target=y['content'],demo_route=decision,reason=topic,review=note,revision=r['action'],
          revision_sha=r['source'],raw_fix=proof['reason'],located=bool(v and v['bound']),
          first_decision=choice,first_review=reason,legacy=o['decision'],correction=fix,
          original_advice=n['used'],cached_demo=source(i,x,d,'demo'),cached_advice=source(i,x,d,'review'),
          cached_fix=proof,visible=len(card(x)['可引用历史']),draft_sha=sha(DK/'draft.jsonl'))
        output.append(z)
    lines(dest/'audit.jsonl',output);lines(dest/'dev_overlap.jsonl',overlap)
    for name in ('demo.tsv','correct.tsv'):
        (dest/name).write_bytes((S/name).read_bytes())
    obj=dict(n=128,fit=read(PANEL)['fit'],dev=[x['id'] for x in dev],pool=420,panel=sha(PANEL),
        summary={k:counts(str(x[k]) for x in output) for k in ('image','demo_valid','demo_route','reason','revision','raw_fix','located','first_decision','legacy')},
        accepted=[x['i'] for x in output if x['correction']],old_accepted=[x['i'] for x in output if x['legacy']=='C'],
        strict_dev=sum(x['strict'] for x in overlap),train_history=streams,fitq=57,devq=92,sealed=False,
        source_code=sha(__file__),proposal=sha(REPORT),archived_model=MODEL,endpoint=ENDPOINT,reviewer='Codex, no independent human annotation',
        files={p.name:sha(p) for p in dest.iterdir()},calls=0)
    dump(dest/'verified.json',obj)
    print(obj['summary'],obj['accepted'],flush=True)
if __name__=='__main__':audit(sys.argv[1])
