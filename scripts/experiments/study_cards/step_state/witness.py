"""Exact identification of named historical facts. Independent event-wise recursion."""
from collections import Counter,defaultdict
from itertools import groupby,product
from math import comb,prod
import numpy as np
from .io import read,sha,use,lines,write,rows
from .stream import full_data
from .identify import build,states,substitute
from .clock_features import history
from .signals import days
from . import ROOT,DIR
NAMES=['leaf','overlap','math']

def advance(state,bit,gap,rel):
    a,b,c=state
    return state if not rel else (a+1,gap,c+1) if bit else (a,b,0)

def reachable(events):
    # Within each timestamp track the number of successes already assigned.
    # Distance is used only to choose the shortest witness. All feasible assignments count.
    prev={((0,-1.,0),0,0):(1,0,0)}
    expect=1;index=-1
    for gap,rows0 in groupby(events,lambda x:x[0]):
        g=list(rows0)
        k=sum(x[2] for x in g);n=len(g)
        expect*=comb(n,k)
        for j,(_,rel,actual,track) in enumerate(g):
            index+=1;result={}
            remaining=n-j-1
            for (state,mask,used),(count,edits,rev) in prev.items():
                low=max(0,k-used-remaining);high=min(1,k-used)
                for b in range(low,high+1):
                    dest=advance(state,b,gap,rel),mask|(b*track),used+b if remaining else 0
                    w,d,z=result.get(dest,(0,1000,0))
                    nd=edits+(actual!=b)
                    if nd<d:d,z=nd,rev|((actual!=b)<<index)
                    # The marker of changed positions uses the sequential event index.
                    result[dest]=(w+count,d,z)
            prev=result
        assert sum(v[0] for v in prev.values())==expect
    return {(s,m):(w,d,z) for (s,m,k),(w,d,z) in prev.items()}

def replay(edits,old,person,seq,it,ref,same=False):
    changed=[e['i'] for j,e in enumerate(seq) if (edits>>j)&1]
    assert edits.bit_length()<=len(seq)
    vals=Counter()
    sy={}
    for e in seq:
        i=e['i'];sy[i]=old[i]^int(i in changed)
        if i in changed:
            key=(e['t'],tuple(it[e['q']]['tags'])) if same else e['t']
            vals[key]+=sy[i]-old[i]
    assert all(v==0 for v in vals.values())
    h,c=history(person,seq,it,sy,'E')
    if ref is not None:
        assert list(ref)==[h,c]
    return changed,sy,(h,c)

def diagnose(r,a,seq,it,y,scorer,stats,ref):
    u=r['u'];t=r['time'];q=r['current']
    seq=[e for e in seq if e['t']<t]
    assert all(e['u']==u for e in seq) and all(seq[i]['t']<=seq[i+1]['t'] for i in range(len(seq)-1))
    tags=set(it[q]['tags']);old=a['views']['E']
    blocks,paths,truth=states(r,seq,it,y,'E',old)
    feat=[substitute(old[0],s) for s in paths]
    info=dict(zip(paths,map(str,scorer(u-1,np.array([x[0] for x in feat]),np.array([x[1] for x in feat]))),strict=True))
    label=info[truth]
    assert stats['answer']==label
    track=sorted({x['i'] for name in NAMES for x in ref[name]['first']})
    assert set(track)<=set(e['i'] for e in seq)
    pos={i:1<<j for j,i in enumerate(track)}
    events=[(days(t,e['t']),bool(tags.intersection(it[e['q']]['tags'])),int(y[e['i']]),pos.get(e['i'],0)) for e in seq]
    z=reachable(events)
    counts=Counter();dist=Counter()
    for (s,m),(w,d,rev) in z.items():
        counts[s]+=w;dist[info[s]]+=w
        assert rev.bit_count()==d and d%2==0
    assert counts=={k:v[0] for k,v in paths.items()} and dist==stats['mass']
    signed=sum(pos[i]*y[i] for i in track)
    assert z[truth,signed][1:]==(0,0)
    result=dict(u=u,q=q,when=t,conditional=truth,pred=label,fixed=len(dist)==1,nstates=len(paths))
    # Conditional counterexamples with the same complete label sequence per item type.
    witnesses={}
    for j,e in enumerate(seq):
        i=e['i']
        if i not in track:continue
        for h,b in enumerate(seq):
            if b['t']!=e['t'] or y[i]==y[b['i']] or it[b['q']]['tags']!=it[e['q']]['tags']:continue
            v=1<<j|1<<h
            changed,sy,fc=replay(v,y,r,seq,it,None,True)
            if list(fc)==list(old):
                witnesses[i]=changed;break
    for name in NAMES:
        links=ref[name]['first']
        assert all(x['i'] in track and x['y']==y[x['i']] for x in links)
        queries=[x['i'] for x in links]
        chosen=sum(pos[i] for i in queries)
        actual=signed&chosen
        keep={}
        for k,good in [('total',lambda s:True),('diagnosis',lambda s:info[s]==label),('features',lambda s:s==truth)]:
            mass=Counter();best=(1000,0)
            bits=lambda m:''.join('1' if pos[i]&m else '0' for i in queries)
            for (s,m),(n,d,v) in z.items():
                if not good(s):continue
                mass[bits(m)]+=n
                if m&chosen!=actual and (d,v)<best:best=(d,v)
            assert mass[bits(signed)]>0
            assert (len(mass)>1)==(best[0]<1000)
            detail=dict(mass=mass,ambiguous=len(mass)>1,known=len(mass)==1 and bool(links))
            if len(mass)>1:
                change,sy,(hh,cc)=replay(best[1],y,r,seq,it,old if k=='features' else None)
                new=str(scorer(u-1,np.array([hh]),np.array([cc]))[0])
                assert new==label or k=='total'
                assert any(i in queries for i in change)
                newbits=''.join(str(sy[i]) for i in queries)
                assert newbits!=bits(signed) and mass[newbits]>0 and len(change)==best[0]
                detail.update(counter=newbits,switched=change,newlabel=new,newstate=[hh[4],hh[7],hh[8]])
            keep[k]=detail
        assert keep['features']['ambiguous']<=keep['diagnosis']['ambiguous']<=keep['total']['ambiguous']
        matching=[witnesses[e] for e in queries if e in witnesses]
        assert bool(matching)<=keep['features']['ambiguous']
        result[name]=dict(old=queries,past=[x['q'] for x in links],value=bits(signed),tag_swap=matching,**keep)
    return result

def verify_small():
    rows0=[(7.,True,1,1),(7.,False,0,2),(7.,True,1,4),(3.,True,0,0),(3.,True,1,0),(3.,False,0,0)]
    for split in range(len(rows0)+1):
        part=rows0[:split]
        mass=Counter();dmin=Counter()
        for pattern in product((0,1),repeat=split):
            if sum(pattern[:3])!=sum(a[2] for a in part[:3]) or sum(pattern[3:])!=sum(a[2] for a in part[3:]):continue
            ys=[(x,p) for p,x in zip(pattern,part) if x[1]]
            run=0
            for _,b in ys[::-1]:
                if not b:break
                run+=1
            key=(sum(b for _,b in ys),min([x[0] for x,b in ys if b],default=-1.),run),sum(x[3]*b for b,x in zip(pattern,part))
            cost=sum(b!=x[2] for b,x in zip(pattern,part))
            dmin[key]=min(cost,dmin.get(key,100))
            mass[key]+=1
        actual=reachable(part)
        assert {k:v[0] for k,v in actual.items()}==mass
        assert {k:v[1] for k,v in actual.items()}==dmin
    return len(rows0)+1

def summary(z):
    obj={}
    for name in NAMES:
        a=[x[name] for x in z]
        b=dict(n=len(z),available=sum(bool(t['old']) for t in a),links=sum(len(t['old']) for t in a),
               tag_swap=sum(bool(x['tag_swap']) for x in a))
        for k in ['total','diagnosis','features']:
            b[k]=dict(changes=sum(t[k]['ambiguous'] for t in a),
                named=sum(t[k]['known'] for t in a),
                with_fixed_diagnosis=sum(e['fixed'] and e[name][k]['ambiguous'] for e in z),
                with_one_swap=sum(len(t[k].get('switched',[]))==2 for t in a),
                links=sum(len({s[j] for s in t[k]['mass']})>1 for t in a for j in range(len(t['old']))))
        obj[name]=b
    return obj

def run(out,mode,source,other,pilot=None):
    from .clock_fit import TRAIN,data
    config=dict(source=sha(use(source,'predictions.jsonl')),queries=sha(use(other,'samples.jsonl')),
                code=sha(DIR/'witness.py'),dp=sha(DIR/'identify.py'),plan=sha(ROOT/'同一诊断下的引用约定.md'),
                tests=verify_small(),api=0)
    write(out/'settings.json',config)
    ev,y,people,it,_=full_data(True)
    cases=rows(use('clock01','samples.jsonl'))
    stats=rows(use(source,'predictions.jsonl'))
    past=rows(use(other,'samples.jsonl'))
    train=np.array([data.assistant_target(z)['diagnosis'] for z in rows(TRAIN)])
    if mode=='smoke':past=past[:12]+past[140:152]
    else:assert mode=='full' and read(use(pilot,'settings.json'))==config
    fn,audit=build(cases,train,np.arange(420),'E')
    write(out/'model.json',audit)
    z=[]
    for r in past:
        j=r['u']-1
        assert j>=420 and people[j]['current']==r['q'] and r['t']==people[j]['time']
        assert cases[j]['id']==stats[j]['id']
        z.append(diagnose(people[j],cases[j],ev[j*199:(j+1)*199],it,y,fn,stats[j]['E'],r))
    lines(out/'samples.jsonl',z)
    report={k:summary(g) for k,g in [('all',z),('stage',z[:140]),('dev',z[140:])] if g}
    if mode=='full':assert len(z)==280 and sum(e['fixed'] for e in z)==238
    write(out/'checks.json',dict(metrics=report,fixed=sum(e['fixed'] for e in z),api=0,tests=config['tests']))
    for k,a in report['all'].items():print(k,a)
