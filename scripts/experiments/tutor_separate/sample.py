"""Only original public inputs, no question editing. Reserve disjoint verification students."""
from pathlib import Path
from ..tutor_contrast.plan import PRE,OLD,elements,hits,exposed
from ..tutor_fork.bank import B,T,rows,read,write,add,digest,split,facts,sys
from ..tutor_repair.task import H,q
from collections import Counter
import random
P=PRE.parent
S=Path(__file__).parent
SOURCES={263:'旧题凭空多出两倍',165:'把据题能算出的相遇时间当成学生所算',95:'仅换性别掩盖偏移量变化',369:'限速不是实测速度',238:'把九整除当成三整除'}
def run(o):
    o.mkdir();ts=rows(PRE/'panel01/train.jsonl');dev=rows(PRE/'panel01/dev.jsonl')
    assert len(ts)==420 and len(dev)==140
    people={v['i']:v for v in ts}
    old=rows(B/'source01/people.jsonl')
    assert len(old)==34
    captured=rows(T/'capture02/result/initial.jsonl')
    assert digest(T/'capture02/result/initial.jsonl')==read(T/'capture02/result/done.json')['hashes']['initial.jsonl']
    v={r['id']:r for r in captured}
    marks=read(B/'source01/prior.json');raw=rows(B/'source01/raw.jsonl')
    for t in old:
        r=v[t['id']];i=t['i'];facts(t)
        assert r['prompt']==t['prompt']==people[i]['prompt']
        z,=[u for u in raw if u['i']==i and u['arm']=='capture02']
        assert r['content']==z['text'] and z['tokens']==r['tokens']
        code,reason=marks[z['key']]
        item=dict(i=i,code=code,reason=reason,text=z['text'],public=t['public'],q=facts(t)[0],issue=SOURCES.get(i))
        add(o/'census.jsonl',item)
        if i in SOURCES:
            assert code in ('A','M','AM')
            add(o/'sources.jsonl',item)
    assert len(rows(o/'sources.jsonl'))==5
    oldids={t['i'] for t in old}
    fit={v['i'] for j in (1,2,3) for v in read(PRE/f'fit01/result/live{j}_examples.json')}
    used=fit|{r['i'] for f in [OLD/'cycle01_in/train.jsonl',OLD/'screen01/confirm.jsonl',P/'tutor_contrast_20261217_r1/trial02_in/targets.jsonl',P/'tutor_fork_20261217_r1/direct01/people.jsonl'] for r in rows(f)}
    assert oldids<=used
    devx=exposed([elements(t)[0] for t in dev])
    sx=exposed([e for i in SOURCES for e in elements(people[i])])
    allx=exposed([e for i in oldids for e in elements(people[i])])
    fitx=exposed([e for i in fit for e in elements(people[i])])
    choices=[]
    for t in ts:
        es=elements(t);i=t['i'];cur,right,bad=facts(t)
        if i in used or len(es)<2 or not right|bad or 'image_' in es[0]:continue
        if any(hits(e,sx) or hits(e,devx) for e in es):continue
        choices.append(dict(t,strict=not any(hits(e,allx) for e in es),alltext=all('image_' not in x for x in es),fit_seen=hits(es[0],fitx),current=cur))
    rng=random.Random(1217);rng.shuffle(choices)
    choices.sort(key=lambda t:(not t['strict'],not t['alltext'],t['fit_seen']))
    sample=[];cur=exposed([])
    for t in choices:
        e=elements(t)[0]
        if hits(e,cur):continue
        sample.append(t);cur=exposed([elements(z)[0] for z in sample])
    assert all(t['id'].split('||')[0] not in {v['id'].split('||')[0] for v in dev+old} for t in sample)
    rng.shuffle(sample)
    for t in sample:add(o/'pool.jsonl',t)
    for t in rows(B/'drop01_in/train.jsonl')[:16]:add(o/'reproduce.jsonl',t)
    rec=dict(pool=len(sample),unique=len(cur[0]),strict=sum(t['strict'] for t in sample),alltext=sum(t['alltext'] for t in sample),fit_seen=sum(t['fit_seen'] for t in sample),pred=Counter(t['prediction'] for t in sample),
       source_counts=Counter(t['code'] for t in rows(o/'census.jsonl')))
    write(o/'receipt.json',dict(rec,program=digest(__file__),hashes={f.name:digest(f) for f in o.iterdir()}))
    print(rec)
if __name__=='__main__':run(Path(sys.argv[1]))
