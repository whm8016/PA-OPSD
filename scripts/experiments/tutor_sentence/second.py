"""Conceal run names for a second, ancillary reading. Never modify DK marks."""
from .panel import *
from collections import Counter
def combine(o,*roots):
    from ..tutor_admit.assess import blind
    o.mkdir()
    b=o.parent
    data={}
    for arg in roots:
        src,k=arg.split("/")
        p=b/src
        assert digest(p/(k+".jsonl"))==read(p/"done.json")["sha"][k+".jsonl"]
        data[k]=rows(p/(k+".jsonl"))
    blind(o,rows(b/"panel01/reserve.jsonl"),data)
def sheet(o,stage):
    o.mkdir()
    b=o.parent;f=b/(stage+'_blind')
    assert read(f/'passed.json')['blind']==digest(f/'blind.jsonl')
    group=rows(b/'panel01/reserve.jsonl')
    for t in group:
        drafts=[dict(j=x['j'],text=x['text']) for x in rows(f/'blind.jsonl') if x['i']==t['i']]
        assert 1<=len(drafts)<=5
        add(o/'anon.jsonl',dict(i=t['i'],visible=elements(t),drafts=drafts))
    write(o/'bound.json',dict(hash=digest(o/'anon.jsonl'),protocol=digest(b/'盲核约定.md'),blind=digest(f/'blind.jsonl')))
def compare(o,source,*stages):
    b=o.parent;f=b/source;o.mkdir()
    m=read(f/'bound.json')
    assert digest(f/'anon.jsonl')==m['hash'] and digest(b/'盲核约定.md')==m['protocol']
    pool={y['j']:y['text'] for x in rows(f/'anon.jsonl') for y in x['drafts']}
    exams=rows(f/'marks.jsonl')
    assert len(exams)==len(pool)==len({x['j'] for x in exams})
    ans={x['j']:x for x in exams}
    assert set(ans)==set(pool) and all(v['why'] and (v['code'] in ['O','O+'] or set(v['code'])<=set('HAMDUX?')) for v in exams)
    import hashlib
    zids={hashlib.sha256((t['id']+'|'+v['text']).encode()).hexdigest():v['j']
        for t,u in zip(rows(b/'panel01/reserve.jsonl'),rows(f/'anon.jsonl'),strict=True) for v in u['drafts']}
    cnt={};mismatched=set()
    total=[]
    for stage in stages:
        base=b/(stage+'_score')
        assert digest(base/'audit.jsonl')==read(base/'summary.json')['sha']
        total.extend(rows(base/'audit.jsonl'))
    for x in total:
        x['j']=zids[x['key']]
        assert pool[x['j']]==x['text']
        k=x['name'];z=ans[x['j']];c=z['code']
        same=x['linked']==(c=='O+')
        if not same:mismatched.add(x['j'])
        cnt.setdefault(k,Counter()).update(dict(n=1,linked=c=='O+',ok=c.startswith('O'),math='M' in c,assume='A' in c,
                         direct='D' in c,history='H' in c,agree=same,exact=set(c)==set(x['code'])))
        add(o/'paired.jsonl',dict(k=k,i=x['i'],j=x['j'],dk=x['code'],review=c,dk_link=x['linked'],why=z['why'],text=x['text']))
    z=dict(counts=cnt,unique=len(pool),different=sorted(mismatched),marks=digest(f/'marks.jsonl'))
    write(o/'result.json',z);print(z)
if __name__=='__main__':globals()[sys.argv[1]](Path(sys.argv[2]),*sys.argv[3:])
