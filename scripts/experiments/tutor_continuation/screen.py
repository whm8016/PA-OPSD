from ..tutor_inheritance.panel import *
from ..tutor_transfer.exposure import PRE as OLD
from ..tutor_branch.source import facts
import random
PILOT=PRE.parent/'tutor_inheritance_20261216_r1'
def run(o):
    o.mkdir()
    tr=rows(PILOT/'pairs01/train.jsonl')
    assert len(tr)==68
    ts=rows(OLD/'panel01/train.jsonl')
    dev=rows(OLD/'panel01/dev.jsonl')
    assert len(ts)==420 and len(dev)==140 and not {ids(t) for t in ts}&{ids(v) for v in dev}
    old={v['i'] for k in range(1,4) for v in read(OLD/f'fit01/result/live{k}_examples.json')}
    used=old|{v['i'] for v in tr}
    items=[s for t in ts if t['i'] in used for s in elements(t)]+[elements(t)[0] for t in dev]
    blocked=exposed(items)
    selected={}
    for t in sorted(ts,key=lambda x:x['i']):
        c,g,h=facts(t)
        if t['i'] in used or not g|h or 'image_' in elements(t)[0] or any(hits(s,blocked) for s in elements(t)):continue
        selected.setdefault(c,t)
    pool=list(selected.values());random.Random(1216).shuffle(pool)
    seen=[];groups=[]
    for t in pool:
        if any(hits(s,exposed(seen)) for s in elements(t)):continue
        groups.append(t)
        seen.extend(elements(t))
        if len(groups)==18:break
    assert len(groups)==len({ids(t) for t in groups})==18
    for t in groups:add(o/'confirm.jsonl',t)
    for x in tr:
        if x['role'] in ('studentA','studentB'):add(o/'feedback.jsonl',x)
    assert len(rows(o/'feedback.jsonl'))==34
    cfg=dict(n=len(groups),pool=len(pool),ids=[v['i'] for v in groups],questions=[facts(v)[0] for v in groups],
        train=digest(OLD/'panel01/train.jsonl'),dev=digest(OLD/'panel01/dev.jsonl'),seed=1216,
        entry=digest(__file__),plan=digest(o.parent/'预注册.md'),files={f.name:digest(f) for f in o.iterdir()})
    print(cfg['pool'],cfg['ids'],cfg['questions'])
    write(o/'config.json',cfg)
if __name__=='__main__':run(Path(sys.argv[1]))
