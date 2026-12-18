"""Offline transfer audit. No cross-student contrast is treated as independent."""
import sys,math
from statistics import mean
from scipy.stats import spearmanr
from ..tutor_repair.task import Path,read,rows,write,digest,add
from .influence import questions
from .smoke import dataset

def group(vs):
    if not vs:return {'n':0}
    p=[u['pred'] for u in vs];d=[u['delta'] for u in vs]
    r=float(spearmanr(p,d).statistic) if min(len(set(p)),len(set(d)))>=2 else None
    out=dict(n=len(vs),rho=r,correct=sum(x*y>0 for x,y in zip(p,d)),rise=sum(x>0 for x in d),
             fall=sum(x<0 for x in d),mean=mean(d),mae=mean(abs(x-y) for x,y in zip(p,d)))
    if all('other' in x for x in vs):
        out.update(stable=sum(u['delta']*u['other']>0 for u in vs),
          both=sum(u['pred']*u['delta']>0 and u['pred']*u['other']>0 for u in vs),
          predicted_up=sum(u['pred']>0 for u in vs),
          stable_up=sum(u['other']>0 and u['delta']>0 for u in vs),
          stable_down=sum(u['other']<0 and u['delta']<0 for u in vs),
          sensitivity=mean(abs(u['delta']-u['other']) for u in vs),
          max_change=max(abs(u['delta']-u['other']) for u in vs),
          other_rho=float(spearmanr(p,[u['other'] for u in vs]).statistic) if r!=None and len({u['other'] for u in vs})>1 else None)
    return out

def score(o,src):
    folder=o.parent/src
    meta=read(folder/'done.json')
    assert all(digest(folder/k)==v for k,v in meta['sha'].items())
    batch=read(folder/'batch.json')
    assert batch['plan']==digest(o.parent/'跨题核验.md')
    data={t['i']:t for t in dataset(o.parent,'inputs01')}
    ids=batch['ids'];assert list(data)==ids
    zero=read(folder/'zero.json')
    assert zero['pred']==digest(folder/'pred.jsonl') and zero['reset']==zero['ref']
    grad={t['i']:t['grad'] for t in rows(folder/'grads.jsonl')}
    steps=rows(folder/'steps.jsonl')
    assert len(steps)==meta['independent_steps']==len(ids)==len({t['sha'] for t in steps})
    assert all(abs(s['norm']-.02)<1e-6 and abs(s['lr']*grad[s['i']]-.02)<1e-7 for s in steps)
    def pairs(k):
        a=rows(folder/(k+'.jsonl'));v={(x['i'],x['j']):x for x in a};assert len(v)==len(a);return v
    p,a,s=map(pairs,['pred','effects','sensitivity'])
    assert set(p)==set(a)=={(i,j) for i in ids for j in ids}
    assert set(s)==set(map(tuple,batch['disjoint'])) and len(s)==36
    base={i:x for i,x in zip(ids,zero['ref'],strict=True)}
    out=[]
    for (i,j),v in a.items():
        x=p[i,j]
        assert (not questions(data[i])&questions(data[j]))==x['disjoint']==((i,j) in s)
        assert math.isclose(x['cosine'],p[j,i]['cosine'],abs_tol=1e-10)
        assert abs(x['pred']-.004*x['cosine']*grad[j])<1e-9 and abs(x['cosine'])<=1.000001
        assert v['initial']==base[j] and v['delta']==v['after']-v['initial']
        u=dict(**x,delta=v['delta'],k=data[i]['kind']+data[j]['kind'])
        if (i,j) in s:u.update(other=s[i,j]['delta'])
        out.append(u)
    o.mkdir()
    for u in out:add(o/'all.jsonl',u)
    cross=[v for v in out if v['disjoint']]
    main=group(cross)
    stats=dict(cross=main,self=group([v for v in out if v['i']==v['j']]),
        overlap=group([v for v in out if v['i']!=v['j'] and not v['disjoint']]),
        no_smoke=group([v for v in cross if not (v['i'] in (2,4) and v['j'] in (186,208))]),
        by_type={k:group([v for v in cross if v['k']==k]) for k in ['HH','HM','MH','MM']},
        by_source={i:group([v for v in cross if v['i']==i]) for i in ids},
        omit_person={i:group([v for v in cross if i not in (v['i'],v['j'])]) for i in ids},
        gate=bool(main['rho'] and main['rho']>0 and main['correct']*2>main['n']),sha=digest(o/'all.jsonl'))
    write(o/'summary.json',stats)
    print(main,stats['gate'])
if __name__=='__main__':score(Path(sys.argv[1]),sys.argv[2])
