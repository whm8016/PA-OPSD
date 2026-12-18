"""Distinguish exact action availability from any explicit citation; descriptive only."""
from .study import *
from statistics import mean
def check(o,src):
    d=o.parent/src;ref=read(d/'summary.json')
    prev=PRE.parent/'tutor_combine_20261217_r1/trend01/items.jsonl'
    assert digest(prev)==ref['source'] and digest(d/'mapped.jsonl')==ref['sha']
    stored=rows(d/'mapped.jsonl')
    by={(x['i'],x['name']):x for x in rows(prev)}
    ts={t['i']:t for t in rows(PRE/'panel01/dev.jsonl')}
    o.mkdir();summary={}
    for k in ref['table']:
        group=[]
        for x in stored:
            if x['name']!=k:continue
            y=by[x['i'],k];assert x['key']==y['key']
            z=dict(**x,explicit=explicit(ts[x['i']],y['text']),history=y['score']['history_score'])
            group.append(z);add(o/'items.jsonl',z)
        assert len(group)==140
        summary[k]=dict(n=140,exact=sum(x['valid'] for x in group),broader=sum(x['explicit'] for x in group),
            exact_only=sum(x['valid'] and not x['explicit'] for x in group),broader_only=sum(not x['valid'] and x['explicit'] for x in group),
            history=mean(x['history'] for x in group),avg=mean(x['avg'] for x in group))
        print(k,summary[k])
    write(o/'summary.json',dict(summary=summary,api=0,source=digest(prev)))
if __name__=='__main__':check(Path(sys.argv[1]),sys.argv[2])
