"""Only historical prefix and item metadata are inspected for membership. Outcomes are joined last."""
from common import *
from panel import Panel
from collections import Counter,defaultdict

RULES=('legacy','full','subject')
def run(out):
    p=Panel(labels=False)
    members=sorted(p.i[p.Bpool],key=lambda i:(p.t[i],i))
    links={r:{} for r in RULES}
    seen={r:{} for r in RULES}
    ties=defaultdict(dict)
    for g in p.groups:
        ev=sorted([int(i) for i in g if p.observed[i]],key=lambda i:(p.t[i],p.q[i],i))
        earliest={}
        for i in ev:earliest.setdefault(p.cluster[i],p.t[i])
        qt={i:set(p.bank[p.q[i]]['paths']) for i in ev}
        candidates=[j for j in ev if p.t[j]==earliest[p.cluster[j]]]
        for i in ev:
            if not p.Bpool[i]:continue
            matched={r:[] for r in RULES}
            for j in candidates:
                if p.t[j]<=p.t[i]:continue
                assert p.cluster[i]!=p.cluster[j]
                if p.tag[i]==p.tag[j]:matched['legacy'].append(j)
                same=qt[i]&qt[j]
                if same:matched['full'].append(j)
                if any(x.split(' > ')[0] in CONTENT for x in same):matched['subject'].append(j)
            for r,h in matched.items():
                links[r][i]=h[0] if h else None
                ties[r][i]=sum(p.t[x]==p.t[h[0]] for x in h)
    info={};written=[]
    for r in RULES:
        assert set(members)==set(links[r])
        a=links['legacy'];b=links[r]
        for i in members:
            j=b[i]
            if j is not None:seen[r].setdefault(j,i)
        for sp in SPLITS:
            ids=[i for i in members if p.Banchor[i] and split(p.u[i])==sp]
            table=Counter()
            for i in ids:
                table['same' if a[i] is not None and a[i]==b[i] else
                      'switch' if a[i]!=None and b[i]!=None else
                      'gained' if b[i]!=None else 'lost' if a[i]!=None else 'both_absent']+=1
            assert sum(table.values())==len(ids)
            match=[i for i in ids if b[i] is not None]
            kept=[i for i in match if seen[r][b[i]]==i]
            info[r,sp]=dict(table,anchors=len(ids),linked=len(match),counted=len(kept),people=len(set(p.u[kept])),
                collision_removed=len(match)-len(kept),ties=sum(ties[r][i]>1 for i in match),
                intact_after=sum(a[i]==b[i] for i in kept))
    for i in members:
        row=dict(i=i,query=p.q[i],u=p.u[i],cutoff=int(p.t[i]),evaluation=bool(p.Banchor[i]),split=split(p.u[i]))
        for r in RULES:
            j=links[r][i]
            row[r]=dict(target=j,candidates_at_first=ties[r][i],counted=j is not None and seen[r][j]==i)
        written.append(row)
    lines(out/'samples.jsonl',written)
    # Now verify against the stored endpoints, then attach labels in isolated files.
    old={x['i']:x.get('next_i') for x in rows(p.lock/'outcomes_B.jsonl')}
    assert old==links['legacy']
    y={z['i']:z['miss'] for z in rows(p.lock/'outcomes_A.jsonl')}
    for r in RULES:
        final=[]
        for i in members:
            j=links[r][i]
            if j is None or seen[r][j]!=i:continue
            assert y[i]==1 and p.u[i]==p.u[j] and p.t[i]<p.t[j] and p.cluster[i]!=p.cluster[j]
            final.append(dict(i=i,j=j,miss=y[j],reveal=int(p.t[j]),cluster=p.cluster[j],intact=j==old[i]))
        assert len({x['j'] for x in final})==len(final)
        lines(out/f'outcomes_{r}.jsonl',final)
    assert sum(info['legacy',sp]['counted'] for sp in SPLITS)==4379
    sign(out,[p.lock/f for f in ('events.jsonl','bank.jsonl','outcomes_A.jsonl','outcomes_B.jsonl','B_fit_pool.jsonl','B.jsonl')]+[DOC/'迁移与换队列约定.md'])
    save(out/'summary.json',{r:{sp:info[r,sp] for sp in SPLITS} for r in RULES})
    for r in RULES:print(r,'dev',info[r,'dev'])
