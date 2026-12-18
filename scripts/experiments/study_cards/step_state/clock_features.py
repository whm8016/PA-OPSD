"""Timestamp interventions. O and E are identical to the previous public/raw and no-ties inputs."""
from itertools import groupby,takewhile
from math import floor
import numpy as np
from .stream import full_data
from .signals import days,build
from .io import sha,use,write,lines,rows
from . import DIR
TYPES=('O','E','S','Clock','Visit','Batch','Reverse')

def core(h):
    n,hit,acc,recent,gap,run=h[3:9]
    return [n,hit,acc,floor(gap),floor(recent),run,round(float(acc),2),n-hit,
            int(acc>.8 and floor(gap)>4),int(acc<.5),int(acc==.5)]

def history(person,seq,it,y,mode):
    # Visit retains time/exposure only for the current batch. Clock changes just the most recent exposure.
    q=person['current'];t=person['time'];tags=set(it[q]['tags'])
    assert all(e['u']==person['u'] and e['t']<=t for e in seq)
    if mode=='Reverse':
        seq=[e for e in seq if e['t']<t]+[e for e in reversed(seq) if e['t']==t]
    visible=[e for e in seq if (mode not in ('E','S','Clock') or e['t']<t) and (mode!='S' or e['q']!=q)]
    rel=[e for e in visible if tags.intersection(it[e['q']]['tags'])]
    outcomes=[e for e in rel if mode!='Visit' or e['t']<t]
    wins=[e for e in outcomes if y[e['i']]]
    n=len(outcomes);nc=len(wins)
    lag=days(t,rel[-1]['t']) if rel else -1
    if mode=='Clock' and any(e['t']==t and tags.intersection(it[e['q']]['tags']) for e in seq):lag=0.
    last=days(t,wins[-1]['t']) if wins else -1
    if mode=='Batch':
        streak=0
        for _,grp in groupby(reversed(outcomes),lambda e:e['t']):
            g=list(grp)
            if not all(y[e['i']] for e in g):break
            streak+=len(g)
    else:streak=len(list(takewhile(lambda e:y[e['i']],reversed(outcomes))))
    h=[len(visible),len(tags),len(rel),n,nc,nc/n if n else -1,lag,last,streak,sum(e['q']==q for e in visible)]
    return h,core(h)

def run(out):
    from ..math_state.common import checked
    frozen=rows(checked('endpoint02','public.jsonl'))
    ev,y,p,it,qm=full_data(True)
    features=[];checked_n=0
    for r,g in zip(p,frozen,strict=True):
        u=r['u'];q=r['current'];t=r['time']
        seq=ev[(u-1)*199:u*199]
        tie=[e for e in seq if e['t']==t]
        old=[e for e in seq if e['t']<t and e['q']!=q]
        assert g['id']==r['id'] and g['q']==q and g['date']==t
        z={m:history(r,seq,it,y,m) for m in TYPES}
        for m,h,c in [('O','h0','c0'),('S','hist','core')]:
            assert np.allclose(z[m][0],g[h],rtol=0,atol=1e-11) and z[m][1]==g[c],(r,m,z[m],g[h],g[c])
            z[m]=g[h],g[c]
        info=build(dict(u=u,t=t,q=q,pos=200),old,y,it,qm,True)
        if tie:
            changed=y.copy()
            for e in tie:changed[e['i']]=1-changed[e['i']]
            for m in ('Clock','E','Visit','S'):
                a,b=history(r,seq,it,changed,m)
                assert np.allclose(a,z[m][0],rtol=0,atol=1e-11) and b==z[m][1]
            assert info==build(dict(u=u,t=t,q=q,pos=200),old,changed,it,qm,True)
            checked_n+=1
        features.append(dict(index=u-1,id=r['id'],q=q,text=g['text'],ties=len(tie),support=sum(info['n']),
          refilled=z['E'][0][6]!=z['Clock'][0][6],coded=q in qm,prior=info['opportunity'],personal=info['own'],
          matches=info['matches'],kc=qm.get(q,{}).get('kc',[]),views=z))
    lines(out/'samples.jsonl',features)
    info=dict(events=len(ev),queries=len(p),toggles=checked_n,
              filled=sum(e['refilled'] for e in features),covered=sum(e['coded'] for e in features),
              fixed=sha(checked('endpoint02','public.jsonl')),raw=sha(use('replica01','events.jsonl')))
    write(out/'checks.json',info);print(info)
