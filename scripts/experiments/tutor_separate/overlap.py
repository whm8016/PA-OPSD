from .sample import *
from ..tutor_repair.task import date
def run(o):
    o.mkdir();b=o.parent;d=b/'trial01_in'
    ts=rows(d/'panel.jsonl')
    assert digest(d/'panel.jsonl')==read(d/'manifest.json')['files']['panel.jsonl']
    orig={t['i']:t for t in rows(PRE/'panel01/train.jsonl')}
    fit=[t['i'] for j in (1,2,3) for t in read(PRE/f'fit01/result/live{j}_examples.json')]
    users=lambda xs:{x['id'].split('||')[0] for x in xs}
    assert not users(ts)&users([orig[i] for i in fit])
    screen=exposed([e for t in ts[:24] for e in elements(t)])
    fit_all=exposed([e for i in fit for e in elements(orig[i])])
    old=exposed([e for t in rows(B/'source01/people.jsonl') for e in elements(t)])
    dev=exposed([elements(t)[0] for t in rows(PRE/'panel01/dev.jsonl')])
    src=exposed([e for i in SOURCES for e in elements(orig[i])])
    a=[]
    for j,t in enumerate(ts):
        assert all(t[k]==v for k,v in orig[t['i']].items())
        es=elements(t);cur=es[0]
        assert not any(hits(e,dev) or hits(e,src) for e in es)
        assert j<24 or not (hits(cur,screen) or any(hits(e,old) for e in es))
        assert all(date(e)<date(cur) for e in es[1:])
        x=dict(i=t['i'],n=len(es)-1,unseen=not hits(cur,fit_all),alltext=t['alltext'],all_new=not any(hits(e,fit_all) for e in es),repeat=hits(cur,exposed(es[1:])),screen_old=j>=24 and any(hits(e,screen) for e in es[1:]))
        a.append(x);add(o/'items.jsonl',x)
    res=dict(train=len(fit),train_unique=len(set(fit)),groups={k:{f:sum(t[f] for t in v) for f in list(a[0])[1:]} for k,v in [('screen',a[:24]),('confirm',a[24:])]})
    print(res);write(o/'summary.json',res)
if __name__=='__main__':run(Path(sys.argv[1]))
