"""Post-generation only. Decompose reference agreement into retrieval, safe availability and use."""
from .panel import *
from ...tutor_repair.task import status
from collections import Counter
REF=BASE.parent/'harness_cross_20261216_r1/main01/paired.jsonl'

def run(out,stage):
    out.mkdir()
    assert digest(REF)=='0e27a638245dc59ea3a35f89f7ca70e5f3bac9e10511961691385e06058bd508'
    tested=stage!='parent'
    sources={'parent':SOURCE/'fit01/result/u16.jsonl'}
    checked(sources['parent'].parent)
    if tested:
        d=read(BASE/('audit_'+stage)/'verified.json')
        assert d['ok'] and d['done']==digest(BASE/stage/'result/done.json')
        checked(BASE/stage/'result')
        for k in ('repair','preserve'):sources[k]=BASE/stage/'result'/(k+'_dev.jsonl')
    dev=rows(BASE/'panel01/dev.jsonl')
    assert digest(BASE/'panel01/dev.jsonl')=='7e3685cf1a0ad8e0ca123d4fa129cd8e3da205651ed08ddfbb0099775be560ef'
    totals={}
    for k,f in sources.items():
        s=Counter()
        for x,y,h in zip(dev,rows(f),rows(REF),strict=True):
            assert x['id']==y['id']==h['id'] and x['q']==h['qid'] and x['prompt']==y['prompt']
            assert x['prediction']==h['old']==y['prediction']
            card=[q(t) for t in split(x)[1][H]]
            assert card==h['A']['visible']
            refs=set(h['refs'])
            v=status(x,y['content'])
            good=set(v['good'])
            used=set(v['refs'])
            measures=dict(n=1,ref=bool(refs),retrieved=bool(refs&set(card)),
                accessible=bool(refs&good),matched=bool(refs&used&set(card)),
                good_match=bool(refs&used&good),safe_match=bool(refs&used&good) and v['safe'],
                safe=v['safe'],first=v['first'] in refs&good,nonempty=bool(y['content']))
            assert measures['retrieved']==h['A']['retrieved']
            add(out/'evidence.jsonl',dict(arm=k,id=x['id'],q=x['q'],refs=sorted(refs),card=card,used=sorted(used),**measures))
            s.update(measures)
        assert (s['n'],s['ref'],s['retrieved'])==(140,69,56)
        totals[k]=s
    print(totals)
    write(out/'stats.json',totals)
    write(out/'done.json',dict(api=0,entry=digest(__file__),refs=digest(REF),sources={k:digest(v) for k,v in sources.items()},hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
