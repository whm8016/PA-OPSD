"""Exact fixed-probability decomposition of student-specific ranking differences."""
from common import *
from score import load
from panel import Panel
from estimates import index,paired,ranks,resample_auc,bounds
from scipy.special import logit
from concurrent.futures import ProcessPoolExecutor
KEYS=['overall','same','across','shared_shift','item_specific']
def decompose(u,c,t,y,p0,p1,B):
    ui=index(u);ci=index(c)
    U=1+int(ui.max());C=1+int(ci.max())
    rng=np.random.default_rng(SEED)
    W=rng.multinomial(U,np.ones(U)/U,size=B).astype(np.int16)
    V=rng.multinomial(C,np.ones(C)/C,size=B).astype(np.int16)
    l,r=ranks(ui,y);uid=ui[l]
    same=t[l]==t[r]
    idx=np.unique(np.column_stack([ui,t]),axis=0,return_inverse=True)[1]
    a,b=logit(p0),logit(p1)
    shift=(np.bincount(idx,weights=b-a)/np.bincount(idx))[idx]
    def comp(z):
        return (z[l]>z[r]).astype(float)+.5*(z[l]==z[r])
    raw1=comp(p0);raw2=comp(p1)
    first=comp(a+shift);last=comp(b-shift)
    # A common shift (or its removal) cannot split exact within-timestamp ties.
    first[same]=raw1[same];last[same]=raw2[same]
    all_=raw2-raw1;shared=.5*(first-raw1+raw2-last)
    delta=np.column_stack([all_,all_*same,all_*(~same),shared,all_-shared])
    assert (shared[same]==0).all() and np.all(delta[:,0]==delta[:,1]+delta[:,2])
    n=np.bincount(uid,minlength=U);active=n>0
    hist=np.stack([np.bincount(uid,q,minlength=U)[active]/n[active] for q in delta.T],axis=1)
    sign,which=np.nonzero(delta)
    W2=rng.multinomial(active.sum(),np.ones(active.sum())/active.sum(),size=B)
    boot=resample_auc(ui,ci,y,uid[sign],ci[l[sign]],ci[r[sign]],which,delta[sign,which],W,V,len(KEYS))
    assert np.nanmax(abs(boot[:,:,0]-boot[:,:,1]-boot[:,:,2]))<1.e-10
    assert np.nanmax(abs(boot[:,:,0]-boot[:,:,3]-boot[:,:,4]))<1.e-10
    interval=bounds(hist.mean(0),W2@hist/active.sum(),boot,KEYS)
    pairs={key:dict(n=v.sum(),better=int((all_[v]>0).sum()),worse=int((all_[v]<0).sum()),same=int((all_[v]==0).sum()),
                people=int(len(set(uid[v])))) for key,v in [('same',same),('across',~same)]}
    return dict(pairs=pairs,people=active.sum(),n=len(l),draws=B,estimate=interval),shift,hist
def worker(args):
    out,sp,B=args
    p=Panel()
    src=source('ms_train01' if sp=='train' else 'ms_ext01')
    outinfo={}
    for task in ('A','B'):
        d,pr,_=load(p,src,task,sp)
        u,c,t,y=(d[k] for k in ['u','cluster','t','y'])
        check=read(source('ms_score01')/f'{task}_{sp}_ci.json')
        result,shift,hist=decompose(u,c,t,y,pr['opportunity'],pr['total'],B)
        z=result['estimate']['overall'];orig=check['auc']['total-opportunity']
        for k in ('person','cluster','both','point'):assert np.allclose(z[k],orig[k],atol=1e-10,rtol=0)
        alternatives=[('legacy','total'),('legacy','opportunity'),('goal','legacy'),('path','legacy'),('goal','total'),('path','total')]
        result['comparators']=paired(u,c,y,pr,alternatives,B)
        np.savez_compressed(out/f'{task}_{sp}_samples.npz',**d,P=pr['opportunity'],T=pr['total'],offset=shift,
             components=hist,eligible=np.array(sorted(set(u[y==1])&set(u[y==0]))))
        save(out/f'{task}_{sp}.json',result)
        outinfo[task+'_'+sp]=dict(people=result['people'],pairs=result['n'],**{k:v['point'] for k,v in result['estimate'].items()})
    return outinfo
def run(out,draws='5000'):
    assert int(draws)==5000
    checkfile(HERE/'estimates.py',read(source('score_check01')/'config.json')['code']['estimates.py'])
    sign(out,[source(k)/'status.json' for k in ['ms_train01','ms_ext01','ms_score01','score_check01']]+[DOC/'人内排序拆解.md'])
    summary={}
    with ProcessPoolExecutor(2) as pool:
        for a in pool.map(worker,[(out,sp,int(draws)) for sp in ('stage','dev','train')]):
            summary.update(a)
    save(out/'summary.json',summary);print(summary['A_dev'],summary['A_stage'])
