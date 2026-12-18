"""After freezing the card positions, look up reference positions. No generation."""
from .panel import *
from .results import pair
from collections import Counter
def run(out):
    out.mkdir()
    p=BASE/'fuse01'
    assert checked(p)['entry']==digest(Path(__file__).with_name('fuse.py'))
    ref=BASE.parent/'harness_release_20261216_r2/paired.jsonl'
    reference=rows(ref)[-280:]
    dev=rows(BASE.parent/'harness_cross_20261216_r1/main01/paired.jsonl')
    summary={}
    for g in ('stage','dev'):
        group=[]
        for i,(x,y) in enumerate(zip(rows(p/'candidates.jsonl'),reference,strict=True)):
            if x['group']!=g:continue
            assert x['id']==y['id'] and x['qid']==y['qid'] and x['positions']['new']==y['positions']
            gold=set(y['content']);good=set(x['good'])
            d=dict(number=i%140+1,id=x['id'],q=x['qid'],refs=y['content'],possible=bool(gold&good))
            for k,v in x['positions'].items():
                d[k]=dict(size=len(v),matched=bool(gold&set(v)),success=bool(gold&good&set(v)),
                          first=bool(gold&good&set(v[:1])),negative=len(set(v)-good))
            if g=='dev':
                a=dev[i-140]
                assert a['id']==x['id'] and d['old']['matched']==a['A']['retrieved'] and d['new']['matched']==a['B']['retrieved']
            add(out/(g+'.jsonl'),d)
            group.append(d)
        assert len(group)==140
        valid=[x for x in group if x['refs']]
        stats={k:{metric:sum(x[k][metric] for x in group) for metric in group[0][k]} for k in x['positions']}
        summary[g]=dict(count=len(valid),possible=sum(x['possible'] for x in group),stats=stats,
            pairs={k:pair(valid,'new',k,'success') for k in ('same','fill')})
        print(g,len(valid),stats)
    write(out/'stats.json',summary)
    write(out/'done.json',dict(api=0,source=digest(p/'done.json'),ref=digest(ref),code=digest(__file__),
        hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
