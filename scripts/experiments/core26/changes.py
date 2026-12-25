"""Pairwise transitions with an exact four-way decomposition of Content. Local only."""
from . import R,S,read,rows,lines,dump,sha
from .stats import paired
from .plan import verify,SPECS
from ..main24.baseline import METRICS
from collections import defaultdict,Counter
from statistics import mean
import sys,math

def state(x):
    a=x['local']
    assert not (x['image'] and (a['M'] or a['step'])) and not (a['M'] and a['step'])
    if x['image']: return 'image'
    return 'error' if a['M'] else ('step' if a['step'] else 'other')

def fact(x):
    a=x['local']
    assert not (a['grounded'] and a['assertion'])
    return 'unfounded' if a['wrong_facts'] else 'belief' if a['B'] else 'linked' if a['grounded'] else 'other'

def cross(x,y):
    return dict(i=x['i'],q=x['q'],strict=x['strict'],old=state(y),new=state(x),old_history=fact(y),new_history=fact(x),
            old_code=y['code'],new_code=x['code'],length=x['tokens']-y['tokens'],
            dimensions={k:x['scores'][k]-y['scores'][k] for k in METRICS}
            if x.get('scores') and y.get('scores') else None)

def present(items):
    n=len(items)
    assert n in (140,72)
    scored=[x for x in items if x['dimensions'] is not None]
    full=len(scored)==n
    def score(xs):
        if not full:return {}
        d={k:sum(x['dimensions'][k] for x in xs)/len(xs) for k in METRICS}
        return dict(dimension=d,delta=mean(d.values()),contribution=sum(sum(x['dimensions'].values()) for x in xs)/4/n)
    res=dict(n=n,n_graded=len(scored),full=full,**score(items))
    for channel,keys in [('math',('old','new')),('history',('old_history','new_history'))]:
        groups=defaultdict(list)
        for t in items:groups['>'.join(t[k] for k in keys)].append(t)
        table={k:dict(n=len(ls),i=[x['i'] for x in ls],length=mean(x['length'] for x in ls),**score(ls))
                for k,ls in sorted(groups.items())}
        assert sum(x['n'] for x in table.values())==n
        if full:
            assert abs(sum(x['contribution'] for x in table.values())-res['delta'])<1e-10
        res[channel]=table
    if full:
        res['math_improved_score_down']=[x['i'] for x in items if x['old']=='error' and x['new']=='step' and sum(x['dimensions'].values())<0]
        res['math_worse_score_up']=[x['i'] for x in items if x['old']!='error' and x['new']=='error' and sum(x['dimensions'].values())>0]
    return res

def analyze(dest,rating,grade='none'):
    plan=verify()
    rat=R/rating
    val=read(rat/'verified.json')
    assert val['summary']==sha(rat/'summary.json') and val['verdicts']==sha(rat/'verdicts.jsonl')
    dest=R/dest;dest.mkdir()
    summary=read(rat/'summary.json')
    outputs=defaultdict(list)
    for a in rows(rat/'verdicts.jsonl'):
        assert len(outputs[a['arm']])+1==a['i']
        outputs[a['arm']].append(a)
    assert set(outputs)==set(SPECS)
    if grade!='none':
        g=R/grade
        v=read(g/'verified.json')
        assert all(sha(g/k)==h for k,h in v['files'].items())
        contrasts=read(g/'contrasts.json')
        from .eval import deck
        sc,refs=deck.source()
        for k,ss in outputs.items():
            for x,y,row in zip(ss,rows(g/(k+'.jsonl')),refs,strict=True):
                assert x['id']==y['id']==row['_key'] and x['q']==y['q']
                assert deck.bind(sc,sc._norm_text(x['response']),sc._norm_text(row['content']))==y['key']
                x['scores']=y['scores']
    result={}
    for subset in ['all','strict']:
        by={k:[x for x in ss if subset=='all' or x['strict']] for k,ss in outputs.items()}
        res={}
        for pair in summary[subset]['pairs']:
            k,j=pair.split('-')
            xs,ys=by[k],by[j]
            assert all(x['id']==y['id'] and x['image']==y['image'] and x['strict']==y['strict'] for x,y in zip(xs,ys,strict=True))
            obs=[cross(x,y) for x,y in zip(xs,ys)]
            if subset=='all':lines(dest/(pair+'.jsonl'),obs)
            obj=present(obs)
            obj['length']=paired([x['q'] for x in xs],[x['tokens'] for x in xs],[x['tokens'] for x in ys])
            for flag,what in [('M','error'),('step','step')]:
                move=sum(int(row['new']==what)-int(row['old']==what) for row in obs)
                p=summary[subset]['pairs'][pair][flag]
                assert move==p['plus']-p['minus']
            if obj['full']:
                c=contrasts[subset][pair]
                assert abs(obj['delta']-c['mean4']['delta'])<1e-10
                for name in METRICS:assert abs(obj['dimension'][name]-c[name]['delta'])<1e-10
            res[pair]=obj
        result[subset]=res
    dump(dest/'summary.json',result)
    dump(dest/'verified.json',dict(plan=sha(R/'plan.json'),supplement=sha(R/'补充分析约定.md'),stats=sha(rat/'verified.json'),
        grade=sha(g/'verified.json') if grade!='none' else None,code=sha(__file__),
        api=0,files={p.name:sha(p) for p in dest.iterdir()}))
    print('transitions',len(result['all']),'with complete scores',sum(x['full'] for x in result['all'].values()))
if __name__=='__main__':analyze(*sys.argv[1:])
