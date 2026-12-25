"""Common-random-number, cluster-weighted gate. No per-item choice and no development data."""
from .common import *
from . import selection
from .ship import verify
from .check import measure
from .update_check import head
from .stats import clustered,delta
from .independent import audit
from tokenizers import Tokenizer
from collections import Counter

def compare(scores,key):
    def f(t):return t['values']['ME']['correct']
    def g(t):return t['values'][key]['correct']
    total=delta(scores,f,g)
    greedy=delta([r for r in scores if r['method']=='greedy'],f,g)
    harm=sum(t['draft']['correct'] and not f(t) for t in scores)
    old=sum(t['draft']['correct'] and not g(t) for t in scores)
    by_cluster=Counter()
    for t in scores:by_cluster[t['cluster']]+=int(f(t))-int(g(t))
    up=sum(n>0 for n in by_cluster.values())
    down=sum(n<0 for n in by_cluster.values())
    return dict(total=total,greedy=greedy,up=up,down=down,harm=harm,prior_harm=old,
        eligible=bool(total['mean']>0 and up>=2 and harm<=old and greedy['mean']>=0))

def run(out,folder,ok=''):
    p,r,s,d=verify(folder)
    candidate=s['candidate']
    tt,v=selection.plan(candidate)
    n=s['n']
    assert s['source']==sha(use(candidate,'verified.json')) and s['experience']==v['plan']
    tasks=rows(p/'tasks.jsonl')
    assert tt[:n]==tasks and len(tasks)==n==d['n']
    assert d['reviews']==24*n and d['steps']==0 and s['views']==selection.VIEWS
    data=rows(r/'samples.jsonl')
    assert len(data)==4*n
    tok=Tokenizer.from_file(str(TOK))
    ref={t['q']:t for t in rows(use('roles02','samples.jsonl'))}
    scores=[]
    for j in range(0,n,s['batch']):
        g=tasks[j:j+s['batch']]
        for rep in range(4):
            start=4*j+rep*len(g)
            for t,z in zip(g,data[start:start+len(g)],strict=True):
                assert (z['rep'],z['dseed'],z['i'],z['q'])==(rep,71000+100*j+rep,t['i'],t['q'])
                x=ref[t['q']]['base']
                assert list(z['views'])==selection.VIEWS
                base=measure(dict(tokens=z['draft'],text=z['raw']),tok,x)
                assert z['draft'][-1]==151645 or len(z['draft'])==36
                for method in ('greedy','sample'):
                    a={}
                    for k in s['views']:
                        q=z['views'][k]
                        assert q['head']==head(dict(t,draft=z['draft']),k)
                        assert q[method]['seed']==81000+100*j+rep
                        a[k]=measure(q[method],tok,x)
                        assert not a[k]['cap'] or len(q[method]['tokens'])==36
                        if a[k]['parsed']:assert audit(a[k],x)==1
                    scores.append(dict(q=t['q'],i=t['i'],u=t['u'],cluster=t['cluster'],rep=rep,method=method,
                                       draft=base,values=a))
    assert len(scores)==n*8
    lines(out/'samples.jsonl',scores)
    cfg=dict(mode=s['mode'],src=s['src'],pass_technical=True,candidate=candidate,n=n,
            api=0,steps=0,folder=folder)
    if s['mode']=='select_full':
        gate=read(use(ok,'verified.json'))
        assert gate['pass_technical'] and gate['src']==s['src'] and gate['n']==8 and n==23
        assert scores[:64]==rows(use(ok,'samples.jsonl')) and len({x['cluster'] for x in scores})==18
        results={k:compare(scores,k) for k in ['M','MN']}
        totals={k:sum(z['values'][k]['correct'] for z in scores) for k in selection.VIEWS}
        transition={}
        for name in ['ok','error','other']:
            choose=lambda t:'ok' if t['correct'] else 'error' if t['parsed'] else 'other'
            g=[z for z in scores if choose(z['draft'])==name]
            transition[name]=dict(n=len(g),**{k:sum(z['values'][k]['correct'] for z in g) for k in selection.VIEWS})
        cfg.update(admitted=all(v['eligible'] for v in results.values()),results=results,totals=totals,transition=transition)
        print(totals,transition,results,cfg['admitted'])
    else:
        assert n==8
        print('Screen pipeline only. No efficacy numbers read until the full panel.')
    write(out/'verified.json',cfg)
