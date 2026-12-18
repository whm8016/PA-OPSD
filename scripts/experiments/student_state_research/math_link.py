"""Same original wrong anchors. Freeze all later event IDs without joining any outcomes."""
from common import *
from collections import Counter,defaultdict
from precise import Precise
from lookup import compare
from structure_edges import bank
RULES=('fixed','operation','same_role','same_condition_role','transfer','strict_transfer')
def run(out,cat='catalogue02'):
    p=Precise(labels=False);tab=bank(cat)
    anchor=sorted(p.i[p.Bpool].tolist(),key=lambda i:(p.t[i],i))
    assert np.all(p.A[p.Banchor])
    sign(out,[p.lock/x for x in ('B.jsonl','B_fit_pool.jsonl','events.jsonl','bank.jsonl')]+[source(cat)/'items.jsonl',DOC/'数学配对与错题定位约定.md'])
    newer=np.asarray([tab[q]['cluster'] for q in p.q])
    eq={(p.cluster[i],newer[i]) for i in p.i}
    assert len(eq)==len(set(p.cluster))
    links={};raw=defaultdict(dict);decision=defaultdict(dict)
    for g in p.groups:
        ev=sorted([int(i) for i in g if p.observed[i]],key=lambda i:(p.t[i],p.q[i],i))
        first={};next_first={}
        for i in ev:
            first.setdefault(p.cluster[i],p.t[i]);next_first.setdefault(newer[i],p.t[i])
        cand=[j for j in ev if p.t[j]==first[p.cluster[j]]]
        for i in ev:
            if not p.Bpool[i]:continue
            label=tab[p.q[i]]['math']
            meta=dict(i=i,q=p.q[i],u=p.u[i],split=split(p.u[i]),evaluation=p.Banchor[i],
                      cutoff_ms=int(round(p.t[i]*1000)),has_code=bool(label),
                      role=bool(label and label['goal_key']),context=bool(label and label['goal_key'] and label['context_group']!='其他'))
            possible=defaultdict(list)
            for j in cand:
                if p.t[j]<=p.t[i]:continue
                assert p.cluster[i]!=p.cluster[j]
                if p.tag[i]==p.tag[j]:possible['fixed'].append(j)
                if label:
                    matches=compare(tab[p.q[i]],tab[p.q[j]])
                    for r in RULES[1:]:
                        if r in matches:possible[r].append(j)
            for r in RULES:
                seq=possible[r];new=[j for j in seq if next_first[newer[j]]==p.t[j]]
                count=sum(p.t[x]==p.t[seq[0]] for x in seq)
                j=seq[0] if seq else None;k=new[0] if new else None
                meta[r]=dict(target=j,new_cluster_target=k,first_ties=count)
            links[i]=meta
    assert set(links)==set(anchor)
    for i in anchor:
        for r in RULES:
            m=links[i][r];j=m['target'];k=m['new_cluster_target']
            m['counted']=j is not None and raw[r].setdefault(j,i)==i
            m['new_counted']=k is not None and decision[r].setdefault(k,i)==i
    lines(out/'samples.jsonl',(links[i] for i in anchor))
    summary={r:{} for r in RULES}
    for r in RULES:
        for sp in SPLITS:
            all_=[links[i] for i in anchor if links[i]['evaluation'] and links[i]['split']==sp]
            coded=sum(z['has_code'] for z in all_);available=sum(z['has_code' if r=='operation' else 'context' if r.endswith('transfer') else 'role'] for z in all_)
            hits=[z for z in all_ if z[r]['target'] is not None];kept=[z for z in hits if z[r]['counted']]
            table=Counter()
            for z in all_:
                a=z['fixed']['target'];b=z[r]['target']
                key='same' if a==b and a is not None else 'switch' if a is not None and b is not None else 'lost' if a is not None else 'gained' if b is not None else 'both_absent'
                table[key]+=1
            v=dict(anchors=len(all_),coded=coded,eligible=available if r!='fixed' else len(all_),linked=len(hits),
                counted=len(kept),users=len(set(z['u'] for z in kept)),collision_removed=len(hits)-len(kept),
                ties=sum(z[r]['first_ties']>1 for z in hits),intact_after=sum(z['fixed']['target']==z[r]['target'] for z in kept),
                new_cluster_changes=sum(z[r]['target']!=z[r]['new_cluster_target'] for z in all_),
                new_cluster_counted=sum(z[r]['new_counted'] for z in all_),**table)
            assert sum(table.values())==len(all_) and v['linked']<=v['eligible']
            summary[r][sp]=v
    save(out/'summary.json',summary)
    save(out/'frozen.json',dict(samples=sha(out/'samples.jsonl'),summary=sha(out/'summary.json'),catalogue=cat,cluster='original',rules=RULES))
    # Only here is the pre-existing outcome table consulted.
    old={r['i']:r.get('next_i') for r in rows(p.lock/'outcomes_B.jsonl')}
    assert old=={i:x['fixed']['target'] for i,x in links.items()}
    target={r['i']:r['miss'] for r in rows(p.lock/'outcomes_A.jsonl')}
    sign(out,[p.lock/'outcomes_A.jsonl',p.lock/'outcomes_B.jsonl'],'label_inputs.json')
    for r in RULES:
        results=[]
        for j,i in sorted(raw[r].items(),key=lambda x:x[1]):
            assert links[i][r]['counted'] and target[i]==1 and p.t[j]>p.t[i] and p.u[j]==p.u[i]
            results.append(dict(i=i,j=j,label=target[j],reveal_ms=int(round(p.t[j]*1000)),intact=j==old[i]))
        assert len(results)==len(set(z['j'] for z in results))
        lines(out/f'outcomes_{r}.jsonl',results)
        print(r,[(z['counted'],z['users'],z['intact_after'],z['new_cluster_changes']) for z in summary[r].values()])
    assert sum(v['counted'] for v in summary['fixed'].values())==4379
