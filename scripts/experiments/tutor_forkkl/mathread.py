"""Secondary blinded, single-reviewer mathematics check. Never substitute for DK or official labels."""
from .evaluate import *
def read_bank(b):
    a=b/'audit_fit03';z=read(b/'math_blind.json')
    assert digest(b/'数学复核.md')==z['rules'] and z['bank']==digest(a/'blind.jsonl')==read(a/'passed.json')['blind']
    assert digest(a/'links.jsonl')==read(a/'passed.json')['links']
    by={x['j']:x for x in rows(a/'blind.jsonl')}
    rule={g['q']:g for g in z['items']}
    assert set(rule)=={x['q'] for x in by.values()} and len(rule)==22
    for g in rule.values():
        for key in ['m','d','u','no','partial']:
            assert set(map(int,g.get(key,'').split()))<={x['j'] for x in by.values() if x['q']==g['q']}
    out={}
    for x in rows(a/'links.jsonl'):
        u=by[x['j']];g=rule[u['q']]
        assert u['i']==x['i'] and u['key']==x['key']
        tags={key:int(str(x['j']) in g.get(key,'').split()) for key in ['m','d','u','no','partial']}
        assert not (tags['m'] and tags['u'])
        out[x['name'],x['i']]=dict(x,q=u['q'],text=u['text'],note=g['note'],**tags)
    assert len(out)==192
    return out
def analyze(o):
    vs=read_bank(o.parent)
    o.mkdir();agg={};pairs={}
    for x in vs.values():add(o/'math.jsonl',x)
    for k in NAMES:
        g=[v for (name,i),v in vs.items() if name==k]
        assert len(g)==48
        stats={key:sum(x[key] for x in g) for key in ['m','d','u','no','partial','limit']}
        stats['macro']=equal_question([(v['q'],v['m']) for v in g])['gain']
        stats['uncertain_max']=equal_question([(v['q'],v['m']+v['u']) for v in g])['gain']
        agg[k]=stats;print(k,stats)
    for a,z in PAIRS:
        ds=[(vs[a,i],vs[z,i]) for k,i in vs if k==a]
        data=equal_question([(x['q'],y['m']-x['m']) for x,y in ds])
        data['lower']=equal_question([(x['q'],y['m']-x['m']-x['u']) for x,y in ds])['gain']
        data['upper']=equal_question([(x['q'],y['m']+y['u']-x['m']) for x,y in ds])['gain']
        data['equal_text']=sum(x['text']==y['text'] for x,y in ds)
        pairs[a+'-'+z]=data;print(a,z,data)
    for q in sorted(set(x['q'] for x in vs.values())):
        ds={k:[v['j'] for (name,i),v in vs.items() if name==k and v['q']==q and v['m']] for k in NAMES}
        add(o/'questions.jsonl',dict(q=q,ids=ds))
    write(o/'summary.json',dict(arms=agg,comparison=pairs,source=digest(o.parent/'math_blind.json'),sha=digest(o/'math.jsonl')))
def confirm(o,src):
    b=o.parent;vs=read_bank(b);d=b/src
    assert digest(d/'all.jsonl')==read(d/'summary.json')['sha']
    raw=rows(d/'all.jsonl');assert len(raw)==len(vs)
    o.mkdir();summary={}
    for k in NAMES:
        mat=[[0]*2 for _ in range(3)]
        for x in raw:
            if x['name']!=k:continue
            v=vs[k,x['i']];assert x['j']==v['j'] and x['text']==v['text']
            mat[2 if v['u'] else v['m']][int(x['math'])]+=1
            if not v['u'] and x['math']!=v['m']:add(o/'disagree.jsonl',dict(**v,dk=x['code'],reason=x['reason']))
        assert sum(map(sum,mat))==48
        summary[k]=mat;print(k,mat)
    write(o/'table.json',dict(row=['not_flagged','M','uncertain'],column=['not_M','M'],matrix=summary))
if __name__=='__main__':{'analyze':analyze,'confirm':confirm}[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
