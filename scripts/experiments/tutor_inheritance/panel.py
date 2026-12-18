"""Rejoin anonymized reviews to untouched 7B generation and actual LoRA receipts."""
from pathlib import Path
from itertools import combinations
from collections import defaultdict,Counter
import sys
from ..tutor_transfer.exposure import elements,exposed,hits,q,stem
from ..tutor_branch.source import PRE,rows,read,write,add,key,digest
from ..tutor_branch.audit import verify
from ..tutor_branch.paths import status
from ..tutor_branch.retrieve import hashfile
PREV=PRE.parent/'tutor_branch_20261216_r1'
def ids(x):return x['id'].split('||')[0]
def split_topics(people,sources):
    by=defaultdict(list)
    for t in people:by[t['current']].append(t)
    assert len(by)==9 and all(len(ls)==2 for ls in by.values())
    assert len(set(ids(t) for t in people+sources))==34
    allsource=exposed([s for t in sources for s in elements(t)])
    assert not any(hits(elements(t)[0],allsource) for t in people)
    assert len(exposed([elements(v[0])[0] for v in by.values()])[1])==9
    visible={a:[s for x in v for s in elements(x)] for a,v in by.items()}
    exclude={a:[q(s) for s in v if hits(s,allsource)] for a,v in visible.items()}
    groups=[]
    for a in sorted(by):
        if exclude[a]:continue
        group={a}
        for g in list(groups):
            if any(hits(s,exposed(visible[a])) for c in g for s in visible[c]):
                groups.remove(g)
                group.update(g)
        groups.append(group)
    return dict(members={a:[t['i'] for t in v] for a,v in by.items()},overlap=exclude,components=[sorted(g) for g in groups])
def run(o):
    o.mkdir()
    prev=PREV
    for name,h in read(prev/'verify02/hashes.json').items():assert digest(prev/name)==h
    proposal=digest(o.parent/'预先约定.md')
    result,panel,m=verify(prev,'drop01')
    probe,src,pm=verify(prev,'probe01')
    assert m['parent']==pm['parent'] and m['lr']==1e-5 and len(m['arms'])==9 and not pm['lr']
    assert digest(panel/'train.jsonl')==digest(src/'train.jsonl')
    people=rows(panel/'train.jsonl')
    teachers=rows(PRE/'panel01/train.jsonl')
    lessons=sum(read(panel/'lessons.json')[:2],[])
    source_ids={x[k] for x in lessons for k in ['i','donor']}
    source=[t for t in teachers if t['i'] in source_ids]
    assert len(source)==len(source_ids)==16
    excluded={t['current'] for t in source}
    assert len(excluded)==8
    held=[t for t in people if t['current'] not in excluded]
    split=split_topics(held,source)
    assert len(held)==18
    checks={}
    old={(r['name'],r['i']):r for r in rows(prev/'impact01/labeled.jsonl')}
    new={(r['name'],r['i']):r for r in rows(prev/'impact02/labeled.jsonl')}
    assert len(old)==len(new)==340
    for tag in ['parent']+['full' if i is None else 'omit'+str(i) for i in m['arms']]:
        folder=probe if tag=='parent' else result
        path=folder/(tag+'.jsonl')
        if tag!='parent':
            rec=read(result/(tag+'_receipt.json'))
            assert rec['count']==2 and rec['delta']>0 and rec['frozen']
            weights=hashfile(prev/'weights02'/tag/'adapter_model.safetensors')
            assert rec['sha']==weights
        else:weights=m['parent']
        checks[tag]=dict(sha=weights,prediction=digest(path))
        for t,v in zip(people,rows(path),strict=True):
            assert v['id']==t['id'] and t['prompt']==v['prompt'] and t['prediction']==v['prediction']
            i=t['i'];a=old[tag,i];c=new[tag,i]
            assert v['content']==a['text']==c['text'] and key(i,v['content'])==a['key']==c['key']
            if t['current'] not in excluded:
                assert c['first']
                add(o/'scores.jsonl',dict(i=i,topic=t['current'],tag=tag,initial=a['code'],label=c['code'],
                   key=c['key'],limit=c['limit'],note=c['note']))
    assert len(set(c['sha'] for c in checks.values()))==10
    config=dict(source=sorted(source_ids),excluded=sorted(excluded),**split,checks=checks,
        proposal=proposal,entry=digest(__file__),labels=digest(o/'scores.jsonl'),api=0)
    write(o/'config.json',config)
    print(split)
if __name__=='__main__':run(Path(sys.argv[1]))
