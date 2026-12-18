"""Reconcile exposure, labels, inherited state, supervision budget and coverage."""
import json
from .blind import *
from .lessons import choose
from ..tutor_lineage.evaluate import diagnosis
from ..tutor_repair.task import date
from datetime import datetime

def evidence(out,end,fit):
    out.mkdir()
    root=out.parent;panel=root/'panel01'
    tr=rows(panel/'train.jsonl');dev=rows(panel/'dev.jsonl')
    assert len({v['id'].split('||')[0] for v in tr+dev})==208
    assert len({x['i'] for x in tr})==68
    assert tr==[dict(rows(PRE/'panel01/train.jsonl')[x['i']-1],role=x['role'],current=x['current']) for x in tr]
    assert dev==rows(PRE/'panel01/dev.jsonl')
    cutoff=exposed([elements(v)[0] for v in dev])
    n=0
    for v in tr+dev:
        cur,*hist=elements(v)
        for u in hist:
            assert datetime.fromisoformat(date(u))<datetime.fromisoformat(date(cur))
            n+=1
        if v in tr:assert not any(hits(h,cutoff) for h in [cur,*hist])
    diagnosis(out,dev)
    assert read(out/'diagnosis.json')==read(PRE/'eval01/diagnosis.json')
    prior={x['i'] for k in range(1,4) for x in read(PRE/f'fit01/result/live{k}_examples.json')}
    held={t['i'] for t in tr if t['role']=='confirm'}
    read_early={t['i'] for t in tr[:12] if t['role']=='confirm'}
    base=read(root/'pool01/pool.json')
    plans={'live':[]}
    rounds=[]
    z=None
    for k,name in enumerate(('phase01','phase02',end)):
        source=root/(name+'_in')
        stage=check(root/name)
        info=read(source/'manifest.json')
        if z:
            assert info['state']==z['state'] and info['weight']==z['sha'] and info['steps']==z['count']
        z=read(stage/'live_receipt.json')
        assert z['count']==2*(k+1)
        batches=read(source/'live.json')
        actual=sum(batches,[])
        pool=read(root/f'pool0{k+1}/pool.json')
        assert actual==choose(pool,k,len(actual))
        frozen=choose(base,k,len(actual))
        ids=lambda batch:[x['i'] for x in batch]
        labels=read(root/f'judgements{k}.json')
        assert len(labels)==34 and not set(map(int,labels))&held
        rounds.append(dict(stage=name,n=len(pool),error=Counter(x['reason'] for x in pool),
            states=Counter(v[0] for v in labels.values()),live=ids(actual),frozen=ids(frozen),
            only_live=sorted(set(ids(actual))-set(ids(frozen))),tok=sum(len(x['step']) for x in actual)))
        plans['live'].extend(batches)
    assert check(root/fit)
    for name in ARMS[2:]:plans[name]=read(root/(fit+'_in')/(name+'.json'))
    identical=lambda a,b:Counter(json.dumps(x,sort_keys=True) for x in sum(plans[a],[]))==Counter(json.dumps(x,sort_keys=True) for x in sum(plans[b],[]))
    assert identical('live','replay') and identical('frozen','once')
    assert not identical('live','frozen')
    assert [x['i'] for x in sum(plans['frozen'],[])]==sum([r['frozen'] for r in rounds],[])
    summary={};by={t['i']:t for t in tr};union=set()
    for arm,groups in plans.items():
        assert len(groups)==6 and all(len(g)==4 for g in groups)
        xs=sum(groups,[])
        learners={x['i'] for x in xs};donors={x['donor'] for x in xs}
        assert learners.isdisjoint(donors) and not (learners|donors)&held
        union.update(learners|donors)
        seen=exposed([z for i in learners for z in elements(by[i])])
        rec=read(root/(end if arm=='live' else fit)/'result'/(arm+'_receipt.json'))
        assert rec['count']==6
        summary[arm]=dict(tokens=sum(len(x['step']) for x in xs),learners=len(learners),topic=len(donors),
            seen_hist=sum(any(hits(h,seen) for h in elements(t)[1:]) for t in dev),sha=rec['sha'],delta_parent=rec['effective'])
    seen=exposed([z for i in union for z in elements(by[i])])
    strict=[v['i'] for v in dev if not any(hits(z,seen) for z in elements(v))]
    report=dict(history=n,prior=sorted(held&prior),early=sorted(read_early),less_exposed=sorted(held-prior-read_early),all_roles_clean=strict,rounds=rounds,arms=summary)
    write(out/'summary.json',report)
    print(n,report['less_exposed'],len(strict),summary)

if __name__=='__main__':evidence(Path(sys.argv[1]),*sys.argv[2:])
