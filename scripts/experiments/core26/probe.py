"""Read the preregistered P0 comparisons; no online model calls."""
from . import *
from .plan import verify,DATA,AUD
from .stats import paired
import sys

def measure(x,c):
    if x['kind']=='X':return dict(margin=0.,sum_margin=0.,good=0.,bad=0.,split=0.,grad=0.,positive=0.)
    v=x['variants'][c]
    return dict(margin=v['g']['avg']-v['b']['avg'],sum_margin=v['g']['total']-v['b']['total'],
                good=v['g']['avg'],bad=v['b']['avg'],split=v['p'][0]-v['p'][1],
                grad=v['favor'],positive=float(v['favor']>0))
def gate():
    p=R/'probe01';z=read(p/'verified.json')
    assert z['plan']==sha(R/'plan.json') and z['n']==128 and z['active']==29 and z['run'].startswith('p0_full')
    assert z['scores']==sha(R/z['run']/'result/scores.jsonl')
    return z['proceed']

def analyze(name,tag):
    from .execute import attest
    opts=verify()['probe'];job=R/name
    a=attest(job)
    assert a['n']==128 and a['active']==29 and not a['short'] and a['steps']==0
    dest=R/tag;dest.mkdir()
    xs=rows(job/'result/scores.jsonl');all_rows=[];summaries={}
    for x in xs:
        ms={k:measure(x,k) for k in 'ABCDEF'}
        all_rows.append(dict(i=x['i'],id=x['id'],q=x['q'],kind=x['kind'],changed=x['split'] is not None,
            split=x['split'],pieces=[engine().decode([i],skip_special_tokens=False) for i in x['pair']],var=ms))
    for key,kinds in [('active','HME'),('all','XHME'),('history','H'),('math','M'),('image','E')]:
        xs0=[x for x in all_rows if x['kind'] in kinds]
        tab={}
        for pair in opts['primary']+opts['secondary']+['E-C','E-D','E-F']:
            left,right=pair.split('-')
            result={}
            for m in list(xs0[0]['var']['A']):
                columns=[[x['var'][branch][m] for x in xs0] for branch in [left,right]]
                r=paired([x['q'] for x in xs0],*columns)
                if key=='all':
                    # No literal counterfactual for inactive records. Only differences are meaningful.
                    r.pop('left');r.pop('right')
                if r['groups']<5:r.pop('low');r.pop('high')
                result[m]=r
            tab[pair]=result
        summaries[key]=tab
    lines(dest/'rows.jsonl',all_rows)
    dump(dest/'summary.json',summaries)
    primary=[summaries['active'][k]['margin'] for k in opts['primary']]
    verdict=any(z['delta']>0 for z in primary)
    z=dict(run=name,n=len(xs),active=sum(x['changed'] for x in all_rows),primary=primary,proceed=verdict,
           plan=a['plan'],scores=sha(job/'result/scores.jsonl'),summary=sha(dest/'summary.json'),api=0,
           kernel_max=max(v['kernel_gap'] for x in xs for v in x['variants'].values()))
    dump(dest/'verified.json',z);print(z)
if __name__=='__main__':analyze(*sys.argv[1:])
