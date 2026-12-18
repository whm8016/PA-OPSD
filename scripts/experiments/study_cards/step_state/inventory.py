"""Make a question-only view separately from training learners and historical responses."""
from collections import Counter,defaultdict
from .io import write, lines, rows, read, sha
from ..math_state.common import public, fields, TRAIN, stem, checked, FOLDS, MONTHS, template, fold
from ..math_state.history import components

def records(public_rows,source=None,start=1):
    people=[]; events=[]; outcomes=[];items={};freq=Counter()
    for k,(p,c,h) in enumerate(public_rows,start):
        cur=fields(c)
        people.append(dict(u=k,id=p["sample_id"],current=cur["qid"],time=cur['date'].isoformat()))
        last=None
        for j,s in enumerate(h+[c],1):
            x=fields(s)
            t=x['date'].isoformat()
            q=x["qid"]
            body=stem(s)
            v=dict(q=q,body=body,tags=list(x['concepts']),kind=s.split('\n')[1].split(':')[0],
                   template=template(body),group='all',split='public',raw=s.split('\n时间:')[0])
            assert items.setdefault(q,v)==v,q
            if source is not None:assert body==source[q]['body']
            assert last is None or last<=t
            last=t
            if j==200:continue
            assert t<=people[-1]['time']
            i=len(events)
            freq[q]+=1
            events.append(dict(i=i,u=k,q=q,t=t,pos=j))
            outcomes.append(dict(i=i,y={'正确':1,'错误':0}[x['result']]))
    assert len(events)==len(people)*199
    return people,events,outcomes,items,freq

def run(out):
    orig={r['q']:r for r in rows(checked("inventory01","items.jsonl"))}
    people,events,outcomes,it,freq=records(public(),orig)
    assert set(orig)==set(it)
    fg=read(FOLDS)['folds']
    sf={i+1:j for j,(_,vs) in enumerate(fg) for i in vs}
    assert len(sf)==len(people)==420
    comps=components(it)
    old=read(checked("history01","clusters.json"))
    assert all(x['cluster']==old[q]['cluster'] for q,x in comps.items())
    for r in people:r.update(user_fold=sf[r['u']])
    for q,v in it.items():
        v.update(cluster=comps[q]['cluster'],item_fold=comps[q]['fold'],n=freq[q],stratum=orig[q]['group'])
    oldmeta=rows(checked('history01','samples.jsonl'))
    oldout=rows(checked('history01','outcomes.jsonl'))
    oldsub={}
    for r,y in zip(oldmeta,oldout,strict=True):
        i=(r['student']-1)*199+r['pos']-1
        e=events[i]
        assert (e['q'],e['t'],outcomes[i]['y'])==(r['q'],r['date'],y['y'])
        assert it[e['q']]['item_fold']==r['fold'] and sf[e['u']]==r['student_fold']
        oldsub[i]=r['index']
    unique=set();batches=Counter();elig=[]
    for e in events:
        i,u,q=e['i'],e['u'],e['q']
        first=(u,q) not in unique
        unique.add((u,q))
        batches[u,e['t']]+=1
        assert (i in oldsub)==(first and it[q]['stratum']!='other')
        e.update(first=first,prior_index=oldsub.get(i))
        if first and e['t'][:7] in MONTHS:elig.append(e)
    assert sum(e['prior_index'] is not None for e in elig)==8851
    count=Counter(e['q'] for e in elig if e['prior_index'] is not None)
    lines(out/"samples.jsonl",people);lines(out/"events.jsonl",events);lines(out/"labels.jsonl",outcomes)
    lines(out/"items.jsonl",sorted(it.values(),key=lambda x:int(x['q'])))
    lines(out/'panel.jsonl',[dict(q=q,n=count[q],body=it[q]['body'],tags=it[q]['tags']) for q in sorted(count,key=int)])
    info=dict(source=sha(TRAIN),folds=sha(FOLDS),people=len(people),events=len(events),batches=len(batches),
        unique=len(unique),tied=sum(n for n in batches.values() if n>1),items=len(it),clusters=len(set(m['cluster'] for m in it.values())),
        replay=len(elig),prior=sum(count.values()),panel=len(count),panel_items=sum(it[q]['stratum']!='other' for q in it),
        sizes=Counter(e['t'][:7] for e in elig),formats=Counter(it[e['q']]['kind'] for e in elig))
    write(out/'counts.json',info);print(info)
