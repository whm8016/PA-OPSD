"""Build the public-only replication cohorts. No references, distal outcomes or current correctness in model inputs."""
from collections import Counter
from .inventory import records
from .io import use,sha,read,rows,write,lines
from ..math_state.common import public,template
from ..math_state.history import components

def run(out):
    sets=public(True)
    train=rows(use('inventory01','samples.jsonl'))
    assert [p['sample_id'] for p,c,h in sets[:420]]==[r['id'] for r in train]
    people,events,outcomes,new,freq=records(sets[420:],start=421)
    items={r['q']:r for r in rows(use('inventory01','items.jsonl'))}
    before=len(items)
    for q,v in new.items():
        if q in items:
            assert all(items[q][k]==v[k] for k in ('body','tags','kind','template'))
    # Never let test items merge previously frozen training clusters.
    clusters={r['template']:r['cluster'] for r in items.values()}
    for q,v in new.items():
        if q not in items:
            v.update(cluster=clusters.get(v['template'],v['template']))
            items[q]=v
    seen=set()
    for e in events:
        e['i']+=83580
        e['first']=(e['u'],e['q']) not in seen
        seen.add((e['u'],e['q']))
        e['prior_index']=None
    for e in outcomes:e['i']+=83580
    for p in people:p.update(user_fold=5 if p['u']<=560 else 6)
    assert len(set(x['id'].split('||')[0] for x in train+people))==700
    assert not {x['current'] for x in train}&{x['current'] for x in people}
    lines(out/'samples.jsonl',people);lines(out/'items.jsonl',items.values())
    lines(out/'events.jsonl',events);lines(out/'labels.jsonl',outcomes)
    info=dict(new_items=len(items)-before,people=len(people),events=len(events),
              eval_first=Counter('stage' if e['u']<=560 else 'dev' for e in events if e['t'][:7]>='2021-01' and e['first']))
    write(out/'counts.json',info)
    print(info)
