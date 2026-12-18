"""Recalculate paired gains, losses, coverage and attributable conditions from archived raw scores."""
from .report import *
from collections import Counter
def verify_report(b,stage,o):
    d=b/('report'+stage);a=b/('audit_fit'+stage)
    summ=read(d/'summary.json');vs=rows(d/'full.jsonl')
    assert digest(d/'full.jsonl')==summ['sha']
    ts=rows(a/'people.jsonl');n=len(ts)
    assert n==(12 if stage=='05' else 16)
    by={(v['name'],v['i']):v for v in vs}
    assert len(vs)==len(by)==n*3
    for k in ['generic','skill','plain']:
        fn=b/('fit'+stage)/'result'/(k+'.jsonl')
        if k=='plain' and stage!='05':fn=b/'fit01/result/gate.jsonl'
        for t,x in zip(ts,rows(fn),strict=True):
            v=by[k,t['i']]
            assert x['id']==t['id'] and x['content']==v['text']
            assert v['valid_pass']==(v['code'] in ['O','O+'] and bool(explicit(t,v['text'])))
            assert v['linked']==(v['valid_pass'] and v['code']=='O+')
        totals={f:sum(by[k,t['i']][f] for t in ts) for f in ('linked','valid_pass','direct','assume','math','history','limit','unclear')}
        assert all(summ['arms'][k][f]==x for f,x in totals.items())
    for name,v in summ['comparisons'].items():
        k,u=name.split('-')
        ids={s:[] for s in ['win','lose','both','neither']}
        for t in ts:
            i=t['i'];x=by[k,i]['valid_pass'];y=by[u,i]['valid_pass']
            ids[['neither','lose','win','both'][2*int(x)+int(y)]].append(i)
        h=v['valid_pass']
        assert len(ids['win'])==h['win'] and len(ids['lose'])==h['lose']
        from scipy.stats import binomtest
        m=h['win']+h['lose']
        assert abs((binomtest(h['win'],m).pvalue if m else 1.)-h['p'])<1e-10
        print(stage,name,ids)
        add(o/'pairs.jsonl',dict(stage=stage,pair=name,**ids))
    assert holm({k:summ['comparisons'][k]['valid_pass']['p'] for k in summ['adjusted']})==summ['adjusted']
    return dict(sha=summ['sha'],students=n)
def verify_all(o,*stages):
    o.mkdir()
    out={stage:verify_report(o.parent,stage,o) for stage in stages}
    write(o/'verified.json',dict(runs=out,sha=digest(o/'pairs.jsonl')))
if __name__=='__main__':verify_all(Path(sys.argv[1]),*sys.argv[2:])
