"""Audit the exact common-token term without changing weights, choices, or thresholds."""
from pathlib import Path
import sys
from statistics import mean
from ..tutor_repair.task import rows,read,write,add
from .verify import close

def split_ce(p,n):
    assert len(p)==3 and len(n)==2 and p[0]==n[0]
    a,b,c=p[0],sum(p[1:]),n[1]
    return dict(a=a,b=b,c=c,common=a/6,mean=a/6+c/2-b/3,total=c-b,rest=c-b/2)

def run(o,stage,out):
    out.mkdir()
    assert read(o/stage/'verified.json')['common_token']['max_gap']==0
    path=o/stage/'result'
    values=iter(rows(path/'equal.jsonl'))
    summary={}
    for arm in ('start','live','fixed','ce','random'):
        views=[]
        for k in ('0','1'):
            scored=[]
            for row in rows(path/(arm+k+'.jsonl')):
                data=next(values)
                assert data['key']==row['key']
                cells=[]
                for j,sign in enumerate(row['signs']):
                    rec=split_ce(*data['ce'][2*j:2*j+2])
                    close(rec['mean']*sign,row['cell'][j])
                    cells.append(dict(sign=sign,**rec))
                add(out/(arm+k+'.jsonl'),dict(key=row['key'],cells=cells))
                scored.append(cells)
            views.append(scored)
        combinations=[l+r for l,r in zip(*views,strict=True)]
        allcells=sum(combinations,[])
        result={key:sum(all(x['sign']*x[key]>0 for x in pair) for pair in combinations) for key in ('mean','rest','total')}
        result.update(n=len(combinations),mean_common=mean(x['common'] for x in allcells),
          neg_common=mean(x['common'] for x in allcells if x['sign']<0),
          pos_common=mean(x['common'] for x in allcells if x['sign']>0),
          flips=sum(x['mean']*x['total']<0 for x in allcells),
          adverse=sum(x['mean']*x['sign']<0<x['rest']*x['sign'] for x in allcells))
        print(arm,result)
        summary[arm]=result
    assert next(values,None) is None
    write(out/'summary.json',summary)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
