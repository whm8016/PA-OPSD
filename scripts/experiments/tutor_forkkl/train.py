from .plan import *
from ..tutor_reflect.prepare import data,exposed,elements,hits,pool
def items():
    base=data(BASE);ts=records(BASE)
    path=BASE/'feedback01/details.jsonl'
    assert digest(path)==read(path.with_name('summary.json'))['sha']
    scores={(x['i'],x['name']):x for x in rows(path)}
    chosen=[]
    for t in ts:
        i=t['i'];v=scores[i,'skill'];a=scores[i,'plain']
        assert t['teacher']['skill'][-1]['content'].split('\n',1)[1]==v['text']
        assert t['teacher']['skill'][2]['content']==a['text']
        if v['pass_checked'] and not a['pass_checked']:
            chosen.append(dict(t,teacher=t['teacher']['skill'],private=t['private']['skill']))
    used={t['i'] for ls in base.values() for t in ls}
    seen=exposed([e for t in ts for e in elements(t)])
    dev=[t for t in pool() if t['i'] not in used and not any(hits(e,seen) for e in elements(t))]
    assert len(chosen)==16 and 272 not in {t['i'] for t in chosen}
    assert len(dev)==48 and len({facts(t)[0] for t in dev})==22
    assert len({t['id'].split('||')[0] for t in dev+chosen})==64
    return chosen,dev
def make(o,kind):
    ts,dev=items();base=o.parent
    assert read(base/'recheck_fit01/passed.json')['passed']
    code={'worker.py':digest(HERE/'learn.py'),'objective.py':digest(HERE/'objective.py')}
    if kind=='short':ts=ts[:2];dev=dev[:8];arms=['live']
    else:
        assert kind=='train' and read(base/'audit_fit02/passed.json')['passed']
        assert code==read(base/'fit02_in/manifest.json')['code']
        arms=['full','fixed','live']
    o.mkdir()
    for t in ts:add(o/'train.jsonl',t)
    for t in dev:add(o/'check.jsonl',t)
    write(o/'manifest.json',dict(stage=o.name.removesuffix('_in'),plan=digest(base/'训练.md'),kind=kind,
        parent=digest(START),arms=arms,code=code,seed=1216,lr=1e-5,steps=len(ts)//2,api=0,
        files={x.name:digest(x) for x in o.iterdir()},labels=digest(BASE/'feedback01/details.jsonl')))
if __name__=='__main__':make(Path(sys.argv[1]),sys.argv[2])
