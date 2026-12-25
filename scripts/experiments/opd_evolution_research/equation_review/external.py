"""Estimate paired effects at the unit preregistered, with separate student sensitivity."""
from .common import *
from .stats import clustered,delta,weights
from .training import SEEDS
from collections import Counter,defaultdict
import numpy as np

def person(d,fn):
    by=defaultdict(list)
    for t in d:by[t['u']].append(fn(t))
    a=np.array([np.mean(by[k]) for k in sorted(by)])
    return dict(people=len(a),mean=float(a.mean()),ci=np.quantile(a[weights(len(a))].mean(1),[.025,.975]).tolist())

def cross(rows,fn,gn,by_seed=True):
    diff=delta(rows,fn,gn)
    if by_seed:
        diff['person']=person(rows,lambda t:float(fn(t))-float(gn(t)))
        diff['seeds']={str(s):delta([t for t in rows if t['seed']==s],fn,gn) for s in SEEDS}
        diff['situations']=len({t['i'] for t in rows})
        effects=defaultdict(list)
        for t in rows:effects[t['i']].append(int(fn(t))-int(gn(t)))
        diff['consensus']=dict(all_up=sum(min(v)>0 for v in effects.values()),all_down=sum(max(v)<0 for v in effects.values()),
            any_up=sum(max(v)>0 for v in effects.values()),any_down=sum(min(v)<0 for v in effects.values()))
    return diff

def choose(r,arm,kind,flag):
    if kind=='pair':return r[arm]['shared'][flag] and r['alternative'][arm]['shared'][flag]
    if kind=='pair_auto':return r[arm]['own'][flag] and r['alternative'][arm]['own'][flag]
    if kind=='alternate':return r['alternative'][arm]['shared'][flag]
    if kind=='old_root':
        return r['alternative'][arm]['shared']['root']==str(r['truth'])
    return r[arm][kind][flag]

def joint(checks):
    assert len(checks)==len(SEEDS)
    out=[];common=None;names=None
    for s,folder in zip(SEEDS,checks,strict=True):
        v=read(use(folder,'verified.json'))
        assert v['seed']==s and v['mode']=='public_read' and v['passed']
        x=rows(use(folder,'base.jsonl'));names=names or ['base',*v['arms']]
        if common is None:common=x
        assert common==x and names==['base',*v['arms']]
        records=rows(use(folder,'samples.jsonl'))
        usefields=('i','q','u','seed','source','partition','repeat','cluster','group','truth','role','body','reference')
        paired={}
        for t in records:
            if t['role_id']:
                g=paired[t['i']]
                a=g.setdefault('alternative',dict(truth=t['truth'],role=t['role'],reference=t['reference']))
                assert a['truth']!=g['truth'] and t['q']==g['q']
            else:a=paired.setdefault(t['i'],{k:t[k] for k in usefields})
            a[t['arm']]={k:t[k] for k in ('draft','shared','own')}
        assert len(paired)==83 and sum('alternative' in t for t in paired.values())==74
        out.extend(paired.values())
    assert len(out)==249 and len({x['u'] for x in out})==73 and len({x['cluster'] for x in out})==41
    return out,names

def summarize(rows,names):
    z={}
    for k in ['draft','shared','own','alternate','pair','pair_auto','old_root']:
        g=rows if k in ('draft','shared','own') else [t for t in rows if 'alternative' in t]
        if not g:continue
        results={}
        for arm in names:
            fn=lambda t:choose(t,arm,k,'correct')
            results[arm]=dict(clusters=clustered(g,fn),counts=[sum(fn(t) for t in g if t['seed']==s) for s in SEEDS],
                   n=len({t['i'] for t in g}))
            if k=='shared':
                results[arm].update(cap=sum(t[arm][k]['cap'] for t in g),
                     extra=sum(t[arm][k]['extra'] for t in g),
                     reasons=Counter(t[arm][k]['reason'] for t in g))
        z[k]=results
    return z

def contrasts(names):
    main=[('live','fixed'),('live','ce'),('live','base'),('fixed','ce'),('fixed','base'),('ce','base')]
    if 'continued' in names:main.extend([('continued','live'),('neutral','continued'),('neutral','live')])
    if 'experience' in names:
        main.extend([('experience',k) for k in ['continued','neutral','live','ce','base']])
    return main

def differences(data,arms,full):
    ans={}
    for kind in ['shared','own','draft','pair','pair_auto']:
        yes=data if kind in ('shared','own','draft') else [t for t in data if 'alternative' in t]
        if not yes:continue
        dif={}
        for l,r in contrasts(arms):
            for metric in (['correct','strict'] if full and kind=='shared' else ['correct']):
                prefix=('strict_' if metric=='strict' else '')+l+'-'+r
                dif[prefix]=cross(yes,lambda t:choose(t,l,kind,metric),lambda t:choose(t,r,kind,metric),full)
        if kind in ('shared','own'):
            for l in arms:
                dif[l+'-unreviewed']=cross(yes,lambda t:choose(t,l,kind,'correct'),
                                           lambda t:t['base']['draft']['correct'],full)
                if kind=='own':
                    dif[l+'-its_draft']=cross(yes,lambda t:choose(t,l,kind,'correct'),
                                              lambda t:t[l]['draft']['correct'],full)
        ans[kind]=dif
    return ans

def run(out,*checks):
    merged,names=joint(checks)
    lines(out/'samples.jsonl',merged)
    cohorts={'all':merged,'current':[t for t in merged if t['source']=='current'],
         'dev_current':[t for t in merged if t['source']=='current' and t['partition']=='dev'],
         'stage_current':[t for t in merged if t['source']=='current' and t['partition']=='stage'],
         'no_repeat':[t for t in merged if not t['repeat']],
         'history':[t for t in merged if t['source']=='history'],
         'draft_ok':[t for t in merged if t['base']['draft']['correct']],
         'draft_wrong':[t for t in merged if t['base']['draft']['reason'] in ('wrong','inconsistent','identity')],
         'draft_fail':[t for t in merged if t['base']['draft']['reason'] not in ('wrong','inconsistent','identity','ok')]}
    for k in sorted({t['group'] for t in merged}):cohorts['group_'+k]=[t for t in merged if t['group']==k]
    for name,subset in cohorts.items():
        if not subset:continue
        n=len({t['i'] for t in subset})
        agg=summarize(subset,names)
        dif=differences(subset,names,name=='all')
        write(out/(name+'.json'),dict(n=n,totals=agg,diffs=dif))
        print(name,n,{k:v['counts'] for k,v in agg['shared'].items()},round(dif['shared']['live-fixed']['mean'],4))
    write(out/'verified.json',dict(inputs=checks,seeds=SEEDS,policy=names,n=83,same_base=True,
            qs=68,clusters=41,people=73,api=0,coverage=29,bootstrap=10000,seed=1218))
