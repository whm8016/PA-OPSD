"""Extract opportunities and condition-specific contrasts from resolved, strictly prior attempts only."""
from collections import defaultdict,Counter
from datetime import datetime
from math import log1p
import numpy as np
from .io import rows,read,lines,write,sha,use
from . import DIR

def days(t,b):
    return (datetime.fromisoformat(t)-datetime.fromisoformat(b)).total_seconds()/86400

def bucket(now,old):
    if not now or not old:return -1
    matched=now['condition']==old['condition']
    if now['operation']!=old['operation']:
        return 4 if matched and now['condition']!='plain' else -1
    return 2*int(not matched)+int(now['goal']!=old['goal'])

def residual(n,r,p):
    return (r-n*p)/(n+4)

def contrasts(n,r,p):
    def sub(a):
        h=sum(n[j] for j in a)
        return h,residual(h,sum(r[j] for j in a),p)
    def diff(a,b):
        na,ra=sub(a);nb,rb=sub(b)
        return ra-rb if na*nb else 0.
    return [sub((0,1,2,3))[1],diff((0,1),(2,3)),diff((0,2),(1,3)),
            diff((0,),(1,2,3)),sub((4,))[1]]

def build(now,old,y,it,Q,keep=False):
    # old is a resolved prefix; repeated questions use the final earlier response for relation features.
    q=now['q'];t=now['t'];got=Q.get(q)
    assert all(v['t']<t and v['u']==now['u'] and v['q']!=q and v['pos']<now['pos'] for v in old)
    x=it[q];leaf=x['tags'][-1]
    p=(1+sum(y[v['i']] for v in old))/(2+len(old))
    leafs=[v for v in old if it[v['q']]['tags'][-1]==leaf]
    c=sum(y[v['i']] for v in leafs)
    f=len(leafs)-c
    age=log1p(days(t,leafs[-1]['t'])) if leafs else -1.
    marks=[y[v['i']] for v in leafs if v['t'][:10]==t[:10]]
    # Fixed-parameter single-leaf BKT. Tied sets receive one simultaneous transition per time.
    belief=.4
    batches=defaultdict(list)
    for s in leafs:batches[s['t']].append(y[s['i']])
    for block in batches.values():
        a=sum(block);b=len(block)-a
        h=.85**a*.15**b*belief
        z=.25**a*.75**b*(1-belief)
        belief=.1+.9*h/(h+z)
    bkt=.25+.60*belief
    plain=[float(x['kind']=='单选'),log1p(len(x['body'])),float('[图]' in x['body']),
           log1p(c),log1p(f),age,float(bool(leafs)),residual(c+f,c,p),log1p(len(marks)),
           residual(len(marks),sum(marks),p),log1p(len(batches))]
    latest={v['q']:v['i'] for v in old}
    by=[[] for j in range(5)]
    matches=[];times=defaultdict(list)
    if got:
        for v in old:
            if latest[v['q']]!=v['i']:continue
            r=bucket(got,Q.get(v['q']))
            if r>=0:
                by[r].append(v)
                times[v['t']].append((r,int(y[v['i']])))
                if keep:matches.append((r,v['i']))
    support=[];n=[];r=[];shift=[0]*5
    for group in by:
        n.append(len(group))
        r.append(int(sum(y[v['i']] for v in group)))
        support.extend((log1p(len(group)),log1p(len(set(v['t'] for v in group))),
                        log1p(days(t,group[-1]['t'])) if group else -1.,float(bool(group))))
    for items in times.values():
        for j,(k,_) in enumerate(items):shift[k]+=items[(j+1)%len(items)][1]
    assert sum(r)==sum(shift)
    return dict(plain=plain,opportunity=support,n=n,r=r,p=float(p),matches=matches,
                own=contrasts(n,r,p),rotate=contrasts(n,shift,p),shift=shift,
                bkt=bkt,correct=int(c),wrong=int(f))

def donor(a,candidates):
    best=None;key=None
    for b in candidates:
        if a['u']==b['u'] or a['t']<=b['t']:continue
        assert a['q']==b['q']
        overlap=sum(i for i,j in zip(a['n'],b['n']) if i==j)
        if not overlap:continue
        rank=(overlap,-abs(a['p']-b['p']),b['t'],-b['i'])
        if key is None or rank>key:best=b;key=rank
    alt=a['r'].copy()
    if best is not None:
        for j,n in enumerate(a['n']):
            if n==best['n'][j]:alt[j]=best['r'][j]
    return dict(donor=None if best is None else best['i'],alt=alt,swap=contrasts(a['n'],alt,a['p']))

def feed(src):
    return [*src['plain'],*src['opportunity'],*src['own'],src['bkt'],src['correct'],src['wrong']]

def loadall():
    it={x['q']:x for x in rows(use('inventory01','items.jsonl'))}
    qmat={x['q']:x for x in rows(use('algebra02','qmatrix.jsonl'))}
    events=rows(use('inventory01','events.jsonl'))
    y=[z['y'] for z in rows(use('inventory01','labels.jsonl'))]
    return it,qmat,events,y

def run(out,mode,smoke=None):
    from ..math_state.common import checked
    from .baseline import orig
    it,qmat,ev,y=loadall()
    spec=dict(code=sha(DIR/'signals.py'),matrix=sha(use('algebra02','qmatrix.jsonl')),
              history=sha(use('inventory01','events.jsonl')),labels=sha(use('inventory01','labels.jsonl')))
    write(out/'spec.json',spec)
    target=[e for e in ev if e['prior_index'] is not None]
    if mode=='smoke':target=target[:220]
    else:assert mode=='full' and spec==read(use(smoke,'spec.json'))
    obs=[];features=[];pools=defaultdict(list)
    actual=orig()
    # Reuse exactly the same history exclusions as the previous 125 cells, including non-candidate questions.
    cl=read(checked('history01','clusters.json'))
    for ix,e in enumerate(target):
        assert ix==e['prior_index'] and e['first']
        u=e['u'];t=e['t'];q=e['q']
        history=[v for v in ev[(u-1)*199:e['i']] if v['t']<t and v['q']!=q]
        a=build(e,history,y,it,qmat,True)
        feats=[feed(a)]
        for k in range(5):
            if it[q]['item_fold']==k:feats.append(feats[0])
            else:feats.append(feed(build(e,[v for v in history if cl[v['q']]['fold']!=k],y,it,qmat)))
        for x,row in zip(actual[ix],feats):
            assert 0<=x[10]<=1 and np.isfinite(row).all()
        assert actual[ix,0,10]==a['p']
        features.append(feats)
        r={**e,**a}
        obs.append(r);pools[q].append(r)
        if ix%3000==0:print('prefixes',ix)
    for r in obs:r.update(donor(r,pools[r['q']]))
    lines(out/'samples.jsonl',obs)
    z=np.asarray(features)
    assert z.shape==(len(obs),6,39)
    np.save(out/'data.npy',z,allow_pickle=False)
    sums=dict(total=len(obs),eligible=sum(bool(r['matches']) for r in obs),
              matched=sum(r['donor']!=None for r in obs),changed=sum(r['own']!=r['swap'] for r in obs),
              shifted=sum(r['own']!=r['rotate'] for r in obs),columns=['T11','Q20','M5','BKT1','PFA2'])
    write(out/'checks.json',sums)
    print(sums)
