"""Hold all three texts and their order fixed. Change one recorded outcome at a time."""
from itertools import combinations
from collections import Counter,defaultdict
import numpy as np
from .io import sha,use,write,rows,read,lines
from .assess import read_models,code_case,compact,overall
from .separate import action
from . import SEED
def build(rows0):
    # 4 edges of the two-bit outcome square. One bit is changed, one kept.
    ans=[]
    assert len(rows0)==4 and len(set(tuple(x['correct']) for x in rows0))==4
    for a,b in combinations(rows0,2):
        v=[j for j in range(2) if a['correct'][j]!=b['correct'][j]]
        if len(v)!=1:continue
        k=v[0]+1
        active=a['code'][k]!='0'
        expected=a['code']!=b['code']
        assert active==expected
        s={}
        for arm in a['out']:
            x,z=a['out'][arm],b['out'][arm]
            local=all(j[k]==a['code'][k] and l[k]==b['code'][k] for j,l in zip(x,z))
            preserve=all(j[0]==l[0] and j[3-k]==l[3-k] for j,l in zip(x,z))
            change=any(j[k]!=l[k] for j,l in zip(x,z))
            same=all(j==l for j,l in zip(x,z))
            hit=all(j==a['code'] and l==b['code'] for j,l in zip(x,z))
            s[arm]=[int(t) for t in (local,preserve,change,same,hit)]
        ans.append(dict(i=a['i'],other=b['i'],group=a['group'],slot=k,active=active,stats=s))
    assert len(ans)==4
    return ans

def run(out,panel,single,*folders):
    models,stats=read_models(panel,folders)
    spec=read(use(panel,'checks.json'));assert spec['mode']=='flip'
    mapping=read(use(single,'mapping.json'))
    cases=[];byid=defaultdict(list)
    for x in rows(use(panel,'combos.jsonl')):
        g=[mapping[q]['oracle'] for q in x['qs']]
        x['code']=action(g[0],g[1:],x['correct'])
        a=code_case(x,models,mapping)
        cases.append(a);byid[a['group']].append(a)
    assert len(cases)==600 and len(byid)==150
    edges=[e for z in byid.values() for e in build(z)]
    lines(out/'samples.jsonl',cases)
    lines(out/'changes.jsonl',edges)
    gs=compact(cases)
    result=overall(cases);result.pop('people')
    for label,active in [('relevant',True),('irrelevant',False)]:
        a=[r for r in edges if r['active']==active]
        result[label]={'n':len(a),'groups':len(set(r['group'] for r in a))}
        for name,arms in gs.items():
            mat=np.array([[r['stats'][arm] for arm in arms] for r in a])
            result[label][name]=dict(zip(['matched_both','preserve_other','changed','same','whole'],mat.mean((0,1)).tolist()))
    result['all_four']={key:[sum(all(x['scores'][arm]['both'] for x in g) for g in byid.values()) for arm in arms] for key,arms in gs.items()}
    write(out/'metrics.json',result)
    write(out/'checks.json',dict(inputs=panel,runs=folders,stats=stats,counts=len(edges),origin=single,api=0))
    print(len(byid),result['relevant']['n'],{k:v for k,v in result['all_four'].items() if '/' not in k})
