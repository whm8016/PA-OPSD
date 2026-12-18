"""Exact extrema of a fixed held-learner logit under every admissible allocation of batch totals."""
from collections import defaultdict
from itertools import product,groupby
from math import comb,prod,log1p,log,isfinite
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import numpy as np
from scipy.special import expit,rel_entr,xlogy
from scipy.sparse import hstack
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction import DictVectorizer
from .io import use,rows,read,sha,lines,write
from . import ROOT,DIR
from .stream import idx,T,L,COL,full_data,relation
from .wide import lr,category,SETS
from .budget import reconstruct
from .totals import COLS
PLAN='概率区间补充约定.md'
assert set(SETS['L'])-set(COLS)==set(T+L)
assert T==['success','failure','leaf_acc','leaf_last','leaf_recent']
assert len(L)==12

def kl(p,q):
    return rel_entr(p,q)+rel_entr(1.-p,1.-q)

def center(a,b):
    assert 0<a<=b<1
    if b-a<1.e-8:return (a+b)/2
    # Equal KL to the two extreme model distributions.
    def entropy(x):return -xlogy(x,x)-xlogy(1-x,1-x)
    # Small ranges can lose precision from entropy subtraction.
    l=np.longdouble(a);h=np.longdouble(b)
    e=lambda x: -x*np.log(x)-(1-x)*np.log1p(-x)
    z=float((e(l)-e(h))/(h-l))
    ans=float(expit(z))
    assert a-1e-10<=ans<=b+1e-10 and abs(kl(a,ans)-kl(b,ans))<1.e-8
    return min(b,max(a,ans))

def selected(order,weights):
    out=[(0.,0)];score=0.;bits=0
    for i in order:
        score+=weights[i];bits|=1<<i;out.append((score,bits))
    return out

def optimum(weights,flags,blocks,bias,alpha,beta):
    # Entries are minimum, witness mask, maximum, witness mask for each leaf success count.
    fixed=0.;known=0;nleaf=sum(flags);const=0
    dp={0:(0.,0,0.,0)}
    for start,stop,k in blocks:
        if not k:continue
        ids=list(range(start,stop))
        if k==len(ids):
            fixed+=sum(weights[start:stop]);known+=sum(flags[start:stop]);const|=((1<<k)-1)<<start;continue
        order=sorted(ids,key=weights.__getitem__)
        yes=[i for i in order if flags[i]];no=[i for i in order if not flags[i]]
        a,b,c,d=(selected(v,weights) for v in (yes,no,yes[::-1],no[::-1]))
        dest={}
        for s in range(max(0,k-len(no)),min(k,len(yes))+1):
            j=k-s
            lp=a[s][0]+b[j][0];lm=a[s][1]|b[j][1]
            hp=c[s][0]+d[j][0];hm=c[s][1]|d[j][1]
            for h,(lo,mn,hi,mx) in dp.items():
                q=h+s
                if q in dest:
                    v,i,w,t=dest[q]
                    dest[q]=(lo+lp,mn|lm,w,t) if lo+lp<v else (v,i,w,t)
                    if hi+hp>w:dest[q]=(*dest[q][:2],hi+hp,mx|hm)
                else:dest[q]=lo+lp,mn|lm,hi+hp,mx|hm
        dp=dest
    left=1.e10;right=-1.e10
    for h,(lo,mn,hi,mx) in dp.items():
        offset=bias+fixed+alpha*log1p(known+h)+beta*log1p(nleaf-known-h)
        if lo+offset<left:left=lo+offset;l=mn|const
        if hi+offset>right:right=hi+offset;r=mx|const
    assert left<=right
    return left,right,l,r,len(dp)

def objective(state,weights,flags,bias,a,b):
    hit=sum(v*f for f,v in zip(flags,state))
    return bias+a*log1p(hit)+b*log1p(sum(flags)-hit)+sum(v*w for v,w in zip(state,weights,strict=True))

def small():
    generator=np.random.default_rng(1218)
    tested=0
    for n in range(1,11):
        for _ in range(6):
            flags=[int(x) for x in generator.integers(2,size=n)]
            weights=generator.normal(size=n).tolist()
            bias,a,b=generator.normal(size=3).tolist()
            split=int(generator.integers(n+1))
            blocks=[(l,h,int(generator.integers(h-l+1))) for l,h in ((0,split),(split,n)) if l<h]
            lo,hi,u,v,_=optimum(weights,flags,blocks,bias,a,b)
            obj=lambda pattern:objective(pattern,weights,flags,bias,a,b)
            truths=[obj(bits) for bits in product((0,1),repeat=n) if all(sum(bits[l:h])==k for l,h,k in blocks)]
            assert abs(min(truths)-lo)<1.e-11 and abs(max(truths)-hi)<1.e-11
            for m,t in ((u,lo),(v,hi)):
                x=[(m>>j)&1 for j in range(n)]
                assert abs(obj(x)-t)<1e-11 and all(sum(x[l:h])==k for l,h,k in blocks)
            tested+=1
    return tested

def mapping(q,past,blocks,rel):
    # All entries available at prediction time. No allocation of the learner's previous successes.
    group=[[] for _ in range(6)]
    flags=[]
    for start,stop,k in blocks:
        by=defaultdict(list)
        for j in range(start,stop):
            kinds,_=rel(q,past[j][1])
            flags.append(int(2 in kinds))
            for a in kinds:by[a].append(j)
        for a,v in by.items():group[a].append(v)
    return group,flags

def expand(past,groups,fixed,coef):
    weights=[0.]*len(past);bias=float(fixed)
    leaf=groups[2]
    for u,g in zip(coef[2:5],(leaf,leaf[-1:],leaf[-3:]),strict=True):
        b=u/(len(g)+3)
        bias+=2.4*b
        for v in g:
            wt=b/len(v)
            for j in v:weights[j]+=wt
    for i,g in enumerate(groups):
        whole=coef[5+2*i]/(len(g)+4)
        recent=coef[6+2*i]/(min(3,len(g))+3)
        for p,vs in enumerate(g):
            wt=(whole+(recent if p>=len(g)-3 else 0.))/len(vs)
            for j in vs:
                weights[j]+=wt;bias-=wt*past[j][2]
    return weights,bias

def rebuilt(bits,groups,past):
    # Independent feature calculation, without any logit coefficients.
    leaf=groups[2]
    successes=[sum(bits[j] for j in v) for v in leaf]
    ok=sum(successes)
    rates=[s/len(v) for s,v in zip(successes,leaf,strict=True)]
    out=[log1p(ok),log1p(sum(len(v) for v in leaf)-ok)]+[(sum(x)+2.4)/(len(x)+3) for x in (rates,rates[-1:],rates[-3:])]
    for g in groups:
        vs=[sum(bits[j]-past[j][2] for j in v)/len(v) for v in g]
        out.extend([sum(vs)/(len(vs)+4),sum(vs[-3:])/(min(3,len(vs))+3)])
    return out

def fitcell(F,y,cat,cell,old):
    leaf,coarse,kc=cat
    tr=np.array(cell['train']);te=np.array(cell['test'])
    def level(rs):return [{'m='+coarse[j]:.15,'l='+leaf[j]:.15} for j in rs]
    dv=DictVectorizer()
    tags=dv.fit_transform(level(tr)),dv.transform(level(te))
    raw=F[tr]
    ss=StandardScaler().fit(raw)
    names=SETS['L']
    selected=idx(names)
    def dense(x):
        v=.1*ss.transform(x)
        v[:,idx(L)]=x[:,idx(L)]*.5
        return v[:,selected]
    def design(a,x):return hstack([a,dense(x)],format='csr')
    a,b=design(tags[0],raw),design(tags[1],F[te])
    clf,full,audit=lr(a,y[tr],b)
    assert audit['sha']==old['gradients']['L']['sha'],(audit,old['gradients']['L'])
    blind=F[te].copy();blind[:,idx(T+L)]=0.
    # Construct the constant part before using a held learner's within-batch allocation.
    fixed=clf.decision_function(design(tags[1],blind))
    beta=clf.coef_[0,tags[0].shape[1]:]
    weights=[float(beta[names.index(v)]*(.5 if v in L else .1/ss.scale_[COL.index(v)])) for v in T+L]
    assert len(weights)==17 and np.max(abs(expit(fixed+F[te][:,idx(T+L)]@weights)-full))<1e-10
    return fixed,weights,full,audit

def calculate(past,blocks,q,rel,bias,coef,expected,y,features):
    groups,flags=mapping(q,past,blocks,rel)
    w,base=expand(past,groups,bias,coef)
    lo,hi,m,n,nstates=optimum(w,flags,blocks,base,*coef[:2])
    p,r=map(float,expit([lo,hi]))
    mid=center(p,r)
    worst=float(max(kl(p,mid),kl(r,mid),0.))
    # Now use held observations solely as witnesses. Check the two endpoints and original vector.
    bits=[y[e[0]] for e in past]
    assert p-1e-9<=expected<=r+1.e-9
    def dot(v):return bias+sum(u*z for u,z in zip(coef,v,strict=True))
    err=max(abs(float(expit(objective(bits,w,flags,base,*coef[:2])))-expected),
            max(abs(a-b) for a,b in zip(rebuilt(bits,groups,past),features,strict=True)))
    for temp,z in ((m,lo),(n,hi)):
        b=[(temp>>j)&1 for j in range(len(past))]
        assert all(sum(b[s:t])==k for s,t,k in blocks)
        err=max(err,abs(dot(rebuilt(b,groups,past))-z))
    assert err<1e-8,err
    assert kl(expected,mid)<=worst+1e-9 and worst<=max(kl(p,(p+r)*.5),kl(r,(p+r)*.5))+1e-9
    return dict(lo=p,hi=r,center=mid,radius=worst,lmask=hex(m),hmask=hex(n),length=len(past),
          mixed=any(0<k<t-s for s,t,k in blocks),nstates=nstates,error=float(err))

def worker(args):
    out,stream,wide,cell,smoke=args
    f=cell['fold'];ext=f==5;held=set(cell['held'])
    ev,y,people,it,qm=full_data(ext)
    F=np.load(use(stream,f'fold{f}.npz'))['features']
    cat=category(it,qm,ev)
    delta,_=reconstruct(ev,y,F,held)
    stages=rows(use(wide,f'splits{f}.jsonl'))
    older=rows(use(wide,f'steps{f}.jsonl'))
    schedules={};audit=[]
    for z,old in list(zip(stages,older,strict=True))[:1 if smoke else None]:
        assert old['fold']==z['fold']
        assert max(ev[i]['t'] for i in z['train'])<min(ev[j]['t'] for j in z['test'])
        assert all(ev[k]['u'] not in held for k in z['train'])
        base,c,p,a=fitcell(F,np.array(y),cat,z,old)
        audit.append(dict(fold=z['fold'],coef=c,logistic=a))
        for j,i in enumerate(z['test']):
            assert i not in schedules and ev[i]['u'] in held
            if not smoke or j%27==0:
                schedules[i]=(float(base[j]),c,float(p[j]),z['fold'])
    rel=relation(it,qm)
    res=[];selected=idx(T+L);pr=COL.index('rasch')
    for u,stream0 in groupby(ev,lambda e:e['u']):
        if u not in held:continue
        past=[];blocks=[]
        for t,block in groupby(stream0,lambda e:e['t']):
            now=sorted([e for e in block if e['first']],key=lambda e:int(e['q']))
            if not now:continue
            for e in now:
                i=e['i']
                if i not in schedules:continue
                assert not past or ev[past[-1][0]]['t']<t
                fixed,weights,p,group=schedules[i]
                result=calculate(past,blocks,e['q'],rel,fixed,weights,p,y,F[i,selected])
                res.append(dict(i=i,u=u,q=e['q'],t=t,fold=group,actual=p,constant=fixed,**result))
            start=len(past)
            past.extend((e['i'],e['q'],float(F[e['i'],pr])) for e in now)
            blocks.append((start,len(past),sum(y[e['i']] for e in now)))
    assert len(res)==len(schedules)
    lines(out/f'points{f}.jsonl',res)
    lines(out/f'fits{f}.jsonl',audit)
    print('fold',f,len(res),max(v['error'] for v in res),flush=True)
    return dict(f=f,n=len(res),cells=len(audit),delta=delta)

def run(out,mode,wide,stream,budget,pilot=None):
    checks=dict(plan=sha(ROOT/PLAN),script=sha(DIR/'envelope.py'),inputs=[sha(DIR/f) for f in ('stream.py','wide.py','totals.py','budget.py')],
                brute=small(),api=0)
    write(out/'settings.json',checks)
    smoke=mode=='smoke'
    if not smoke:assert mode in ('full','external') and read(use(pilot,'settings.json'))==checks
    cells=rows(use(wide,'samples.jsonl'))
    if smoke:cells=cells[:1]
    lines(out/'samples.jsonl',cells)
    jobs=[(out,stream,wide,c,smoke) for c in cells]
    if len(jobs)>1:
        with ProcessPoolExecutor(max_workers=2) as executor:a=list(executor.map(worker,jobs))
    else:a=[worker(jobs[0])]
    obs=[v for c in a for v in rows(out/f"points{c['f']}.jsonl")]
    prev={r['i']:r for r in rows(use(budget,'predictions.jsonl'))}
    if not smoke:assert len(obs)==len(prev) and set(prev)==set(e['i'] for e in obs)
    err=0.
    for row in obs:
        r=prev[row['i']]
        err=max(err,abs(row['actual']-r['p']['L']))
        assert all(row[k]==r[k] for k in ('q','u','fold','t'))
        row.update(cluster=r['cluster'],y=r['y'],p=dict(L=row['actual'],Center=row['center'],Average=(row['lo']+row['hi'])/2,
            Tot=r['p']['Tot'],P2=r['p']['P2']))
    assert err<1.e-10
    lines(out/'predictions.jsonl',obs)
    write(out/'verified.json',dict(folds=a,observations=len(obs),preserved=err,worst=max(e['error'] for e in obs),
         wide=wide,stream=stream,baseline=budget,api=0))
    print(len(obs),err,checks['brute'])
