"""Build signed within-previous-batch contrasts. No response and no final item frequencies."""
from common import *
from precise import Precise
from structure_edges import bank
from semantic import EMB
from numba import njit
from scipy.sparse import csr_matrix
from collections import defaultdict
CHANNELS=('semantic','path','operation','direction')
@njit(cache=False)
def sides(t,c,op,role,cond,sim,path):
    n=len(t)
    weights=np.zeros((4,n,n))
    for i in range(n):
        start=0
        while start<n and t[start]<t[i]:
            end=start+1
            while end<n and t[end]==t[start]:end+=1
            if end-start>1:
                hi=-9.;lo=9.
                for j in range(start,end):
                    if c[i]==c[j]:continue
                    hi=max(hi,sim[i,j]);lo=min(lo,sim[i,j])
                for k in range(4):
                    if k==0 and hi-lo<=1.e-10:continue
                    if k==2 and op[i]==0:continue
                    if k==3 and (op[i]==0 or role[i]==0):continue
                    pos=0;neg=0
                    for j in range(start,end):
                        if c[i]==c[j]:continue
                        if k==0:
                            if abs(sim[i,j]-hi)<1.e-12:good=True
                            elif abs(sim[i,j]-lo)<1.e-12:good=False
                            else:continue
                        elif k==1:good=path[i,j]
                        elif k==2:
                            if op[j]==0:continue
                            good=op[i]==op[j]
                        else:
                            if op[j]!=op[i] or role[j]==0:continue
                            good=role[i]==role[j] and cond[i]==cond[j]
                        if good:weights[k,i,j]=1.;pos+=1
                        else:weights[k,i,j]=-1.;neg+=1
                    for j in range(start,end):
                        if pos*neg==0:weights[k,i,j]=0.
                        elif weights[k,i,j]>0:weights[k,i,j]=1./pos
                        elif weights[k,i,j]<0:weights[k,i,j]=-1./neg
            start=end
    return weights
def run(out,cat='catalogue02'):
    p=Precise(labels=False);tab=bank(cat)
    checkfile(EMB,read(source('semantic01')/'inputs.json')[str(EMB.relative_to(ROOT))])
    sign(out,[EMB,p.lock/'events.jsonl',p.lock/'bank.jsonl',source(cat)/'items.jsonl',DOC/'同批历史差异与语义.md'])
    data=read(EMB)
    m=1+max(tab);vec=np.zeros((m,768))
    for q in p.bank:vec[q]=data[str(q)]
    del data
    assert np.all(np.linalg.norm(vec[p.q],axis=1)>0)
    vec/=np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1.e-10)
    def labels(fn):
        name={};a=np.zeros(m,np.int32)
        for q,v in tab.items():
            s=fn(v)
            if s:a[q]=name.setdefault(s,1+len(name))
        return a
    code,role,cond=[labels(lambda z:z['math'][k] if z['math'] else None) for k in ('op','goal_key','condition')]
    cl=labels(lambda z:z['cluster'])
    z={};x=[];y=[]
    for q,v in tab.items():
        for a in set(v['paths']):
            x.append(q);y.append(z.setdefault(a,len(z)))
    map0=csr_matrix((np.ones(len(x),bool),(x,y)),shape=(m,len(z)))
    pack=[[] for _ in CHANNELS]
    for group in p.groups:
        g=group[p.observed[group]]
        q=p.q[g];a=vec[q];b=map0[q]
        assert (p.t[g][1:]>=p.t[g][:-1]).all()
        mat=sides(p.t[g],cl[q],code[q],role[q],cond[q],a@a.T,(b@b.T).toarray())
        for k,L in enumerate(mat):
            ix,jx=np.nonzero(L)
            if len(ix):pack[k].append((g[ix],g[jx],L[ix,jx]))
    stats={};summary=[]
    for name,raw in zip(CHANNELS,pack):
        r,c,h=[np.concatenate(group) for group in zip(*raw)]
        assert (p.t[c]<p.t[r]).all() and (p.u[c]==p.u[r]).all() and (cl[p.q[c]]!=cl[p.q[r]]).all()
        start=np.flatnonzero(np.r_[True,(r[1:]!=r[:-1])|(p.t[c[1:]]!=p.t[c[:-1]])])
        assert np.allclose(np.add.reduceat(h,start),0) and np.allclose(np.add.reduceat(abs(h),start),2)
        row=r[start]
        count=np.bincount(row,minlength=p.N);B=np.cumsum(count)[row]-np.arange(len(row))
        assert (B>0).all() and (B<=count[row]).all()
        last=np.full(p.N,-1,np.int32);last[row[B==1]]=c[start[B==1]]
        recent=B<=3
        a=p.i[p.A&(count>0)]
        np.savez_compressed(out/f'{name}.npz',r=r,c=c,h=h,start=start,row=row,recent=recent,count=count,last=last)
        stats[name]=dict(edges=len(r),groups=len(row),targets=len(set(row)),eligible=len(a),people=len(set(p.u[a])),
            split={s:int(sum(split(p.u[i])==s for i in a)) for s in SPLITS})
        summary.extend([dict(i=i,channel=name,n=count[i],latest=last[i]) for i in a])
        print(name,stats[name],flush=True)
    save(out/'summary.json',stats);lines(out/'samples.jsonl',summary)
