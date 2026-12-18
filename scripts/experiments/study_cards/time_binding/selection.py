"""Selection conditioned on availability. References never enter the generator."""
from .compare import *
from ..harness import cross_analysis as ca
from math import comb
from collections import Counter

def card_metrics(x,t,text):
    entries=split(x)[1][H]
    c=t['qid'];refs=set(t['refs'])
    assert entries==t['A']['records'] and x['q']==c
    ids=list(dict.fromkeys(q(u) for u in entries if q(u)!=c))
    visible=set(ids)
    ref=refs&visible
    used=(ca.mentioned(text)-{c})&visible
    status_=status(x,text)
    k=len(used)
    n=len(ids)
    first=status_['first']
    expected=1-comb(n-len(ref),k)/comb(n,k)
    return dict(k=k,matched=bool(used&ref),first=first in ref,good=status_['hit'],
        first_copy=bool(ids and first==ids[0]),any_copy=bool(ids and ids[0] in used),
        other_only=bool(used&ref) and first not in ref,
        leading=bool(set(ids[:k])&ref),expected=expected,used=sorted(used),
        official_hit=bool(used&refs),silent=status_['silent'],outside=status_['outside'])

def run(out,folder):
    out.mkdir()
    baseline=ca.load(BASE.parent/'harness_cross_20261216_r1',['A'])
    dev=read(BASE/'full_panel01/dev.jsonl')
    if folder=='base':
        paired=[dict(id=t['id'],uniform=dict(text=t['A']['text'])) for t in baseline]
        arms=['uniform']
    else:
        info=load(BASE/folder/'verified.json')
        assert info['ok'] and info['hashes']['paired.jsonl']==sha(BASE/folder/'paired.jsonl')
        paired=read(BASE/folder/'paired.jsonl');arms=list(ARMS)
    group=[]
    for x,t,y in zip(dev,baseline,paired,strict=True):
        assert x['id']==t['id']==y['id'] and y['uniform']['text']==t['A']['text']
        a=t['A'];ids=a['visible'];ref=set(t['refs']);good=facts(x)[1]
        match=bool(ids and ids[0] in ref)
        row=dict(number=t['i'],q=t['qid'],id=x['id'],refs=sorted(ref),available=a['retrieved'],ids=ids,copy_hit=bool(ids and ids[0] in good),
                 copy_match=match,good_available=bool(ref&good),first_good=next((i for i in ids if i in good),None) in ref,
                 hard=bool(a['retrieved'] and not match),good_count=len(good))
        for name in arms:
            row[name]=card_metrics(x,t,y[name]['text'])
        assert row['uniform']['matched']==a['matched']
        group.append(row)
    assert len(group)==140 and sum(x['copy_hit'] for x in group)==133
    assert sum(x['available'] for x in group)==56 and sum(x['hard'] for x in group)==16
    assert sum(x['uniform']['matched'] for x in group)==48
    write(out/'paired.jsonl',group)
    summary={}
    groups={'all':group,'refs':[v for v in group if v['refs']],'available':[v for v in group if v['available']],
            'front':[v for v in group if v['copy_match']],'behind':[v for v in group if v['hard']],
            'multi':[v for v in group if v['available'] and v['good_count']>1]}
    for name,g in groups.items():
        s=dict(n=len(g),questions=len(set(x['q'] for x in g)))
        for k in ('copy_hit','copy_match','first_good','good_available'):s[k]=sum(x[k] for x in g)
        for a in arms:
            s[a]={k:sum(x[a][k] for x in g) for k in ('matched','first','first_copy','any_copy','good','leading','expected','k','other_only','silent','outside')}
        s['deltas']={}
        for u,v in combinations(arms,2):
            for k in ['matched','first','first_copy','good']:
                s['deltas'][v+'_'+u+'_'+k]=describe([x[v][k]-x[u][k] for x in g],[x['q'] for x in g])
        summary[name]=s
        print(name,s['n'],[[s[a][k] for k in ['matched','first','leading','first_copy','good']] for a in arms])
    save(out/'summary.json',summary)
    save(out/'done.json',dict(source=folder,code=sha(Path(__file__)),api=0,hashes={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
