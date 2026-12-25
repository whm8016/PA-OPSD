"""Audit new role and equation against the frozen primary source."""
from .common import *
from .equation import assess,root,Unsupported
from collections import Counter
def run(out):
    a=prior('algebra02','samples.jsonl')
    table={r['q']:r for r in rows(a) if r['active']}
    people,events,y,it=inputs()
    data=[s.split('\t') for s in (DIR/'roles.tsv').read_text('utf8').splitlines()]
    assert len(data)==len(set(x[0] for x in data))
    entries=[]
    for q,role,eq in data:
        m=table[q]
        assert m['body']==it[q]['body'] and '[图]' not in m['body']
        z=assess(eq,m['base'])
        entries.append(dict(q=q,role=role,reference=eq,form=m['equation'],base=m['base'],
                     group=m['operation'],condition=m['condition'],partial=m['partial'],body=m['body'],
                     verified=z['correct'] and root(m['equation'])==m['base'],comparison=z))
    lines(out/'samples.jsonl',entries)
    missing=[r['q'] for r in table.values() if r['kind']!='F' and '[图]' not in r['body'] and r['q'] not in set(z[0] for z in data)]
    bad=[r for r in entries if not r['verified']]
    print('not covered',missing,'not verified',bad)
    assert not bad
    keys={r['q'] for r in entries}
    totals={t:dict(n=len(pt),eq=sum(p['current'] in keys for p in pt),
                    distinct=len(set(p['current'] for p in pt)&keys))
           for t,pt in [('train',people[:420]),('stage',people[420:560]),('dev',people[560:])]}
    cfg=dict(n=len(entries),primary=sha(a),roles=sha(DIR/'roles.tsv'),coverage=totals,api=0,updates=0)
    write(out/'verified.json',cfg)
    print(cfg)
