"""Checks of what was actually received and whether all outputs changed."""
import re,sys
from . import *
from ..dk_teacher128 import card,header
from .baselines import SOURCES
def check(tag,*arms):
    d=R/tag
    d.mkdir()
    original=rows(A/'first_fit01/payload/dev.jsonl')
    found={key:rows(job/'result/responses.jsonl') for key,(job,_) in SOURCES.items()}
    for arm in arms:
        p=R/(arm+'_fit01')
        assert read(p/'verified.json')['text_sha']==sha(p/'result/responses.jsonl')
        found[arm]=rows(p/'result/responses.jsonl')
    n=lambda text:set(re.findall(r'\[([0-9]+)\]',text))
    ids={}
    for i,x in enumerate(original):
        old=card(x)['可引用历史']
        ids[x['id']]={r.split(']',1)[0].lstrip('[') for r in old}
        assert all(y[i]['id']==x['id'] for y in found.values())
    results={}
    for arm,dev in found.items():
        outside=0
        bracket=0
        claim=0
        for x,y in zip(original,dev,strict=True):
            numbers=n(y['content'])-{header(x).splitlines()[1].strip('[]')}
            bracket+=bool(numbers)
            outside+=bool(numbers-ids[y['id']])
            claim+=bool(re.search('掌握|思路.{0,3}(正确|对的)|已经会|熟练',y['content']))
        results[arm]=dict(bracket=bracket,outside=outside,words=claim,capped=sum(len(x['tokens'])==192 for x in dev),
                          same={a:sum(y['tokens']==z['tokens'] for y,z in zip(dev,other,strict=True)) for a,other in found.items()})
    dump(d/'verified.json',dict(n=140,arms=results,api=0))
    for k,m in results.items():print(k,m['bracket'],m['outside'],m['words'],m['capped'],m['same'].get('blend'))
    for a in arms:
        tab=rows(R/(a+'_fit01/result/rollouts.jsonl'))
        agg=[]
        for i,(x,y) in enumerate(zip(rows(R/'data01/data.jsonl'),tab,strict=True)):
            if not x['active']:continue
            assert y['i']==i
            agg.append(dict(i=i+1,k=y['k'],h=y['h'],eligible=y['available'],used=y.get('kl',{}).get('n',0),kind=x['kind'],fix=x['step'],live=y['live_text']))
        lines(d/(a+'.jsonl'),agg)
        print(a,len(agg),sum(x['used']>0 for x in agg),sum(x['eligible']>0 and x['kind']=='math' for x in agg))
if __name__=='__main__':check(*sys.argv[1:])
