"""Fixed linear model with target semantics and earlier within-batch performance differences."""
from common import *
from precise import Precise
from within_edges import CHANNELS
from features import P,H,A,X,S
from model import catrow,find_dupes,fit_lr
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
import scipy.sparse as sp
from scipy.special import expit
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
ARMS=['opportunity','total','item','text']+[k+tag for k in CHANNELS for tag in ['_opp','']]
def controls(p,fit,te,cnt,rate):
    pool=defaultdict(list)
    for j in p.i[p.observed&fit]:pool[p.q[j]].append(j)
    refs={k:np.array(v) for k,v in pool.items()}
    selected=np.full((p.N,len(CHANNELS)),-1,np.int32)
    for i in te:
        if p.q[i] not in refs:continue
        candidates=refs[p.q[i]]
        diff=np.abs(rate[candidates]-rate[i])
        ok=(diff<=.05)&(p.t[candidates]<p.t[i])
        c=candidates[ok]
        if not len(c):continue
        c=c[np.lexsort((c,-p.t[c],diff[ok]))]
        hit=(cnt[c]==cnt[i])&(cnt[i]>0)
        j=np.flatnonzero(hit.any(0))
        selected[i,j]=c[np.argmax(hit[:,j],axis=0)]
    for k in range(len(CHANNELS)):
        a=p.i[selected[:,k]>=0];b=selected[a,k]
        assert np.all(fit[b]&~fit[a]&(p.t[b]<p.t[a])&(p.q[b]==p.q[a])&(p.u[b]!=p.u[a]))
        assert np.all((cnt[a,k]==cnt[b,k])&(cnt[a,k]>0)&(abs(rate[a]-rate[b])<=.05))
    return selected
def material(p,root,feat,f,te):
    with np.load(feat/f'fold{f}.npz') as a:
        base=a['base'];mu=a['mu'];rot=a['rot'];mixed=a['mixed']
    with np.load(feat/'static0.npz') as a:values=[a['public'],base]
    D={};names=list(S)+list(X);ix={}
    counter=[]
    for key in CHANNELS:
        with np.load(root/f'{key}.npz') as z:
            r,c,h,start,row,ct,last,recent=[z[k] for k in ['r','c','h','start','row','count','last','recent']]
        def sum0(v):return np.bincount(row,v,minlength=p.N)
        def diff(v):return np.add.reduceat(v[c]*h,start)
        def aggregate(v):
            return np.column_stack((sum0(v)/(ct+4),sum0(v*recent)/(np.minimum(ct,3)+3)))
        raw=diff(p.y);prior=diff(mu);rx=diff(rot)
        varies=(np.minimum.reduceat(p.y[c],start)!=np.maximum.reduceat(p.y[c],start))
        assert (abs(raw[~varies])<1.e-12).all()
        residual=aggregate(raw-prior);fake=aggregate(rx-prior)
        eligible=sum0(np.maximum.reduceat(mixed[c],start))>0
        moved=sum0(np.maximum.reduceat(p.y[c]!=rot[c],start))>0
        assert np.allclose(residual[~eligible],fake[~eligible],atol=1e-12,rtol=0)
        D[key]=dict(eligible=eligible,moved=moved,real=residual,fake=fake,ct=ct,mixed=sum0(varies)>0,
                  differs=sum0(abs(raw)>1e-12)>0,actual=aggregate(raw))
        counter.append(ct)
        gap=np.where(ct>0,np.log1p(np.maximum(0.,(p.t-p.t[last])/86400)),-1.)
        x=np.column_stack([np.log1p(ct),ct>0,gap,aggregate(prior),residual])
        names0=['n','seen','time','expected','exp3','difference','diff3']
        ix[key]=np.arange(len(names),len(names)+x.shape[1])
        names +=[key+'_'+s for s in names0];values.append(x)
    selected=controls(p,p.masks(f)[0],te,np.column_stack(counter),base[:,X.index('total')])
    for j,k in enumerate(CHANNELS):D[k]['donor']=selected[:,j]
    v=np.column_stack(values)
    assert np.isfinite(v).all() and v.shape[1]==len(names)
    return v,D,names,ix,base[:,1]
def cell(out,p,materialized,feat,f,month,tr,te,small):
    v,D,names,ix,peer=materialized
    with np.load(feat/f'{f}_{month}.npz') as z:
        assert np.array_equal(np.unique(p.q[tr]),z['ids'])
        sem=z['z']
    sub=np.r_[tr,te]
    raw=v[sub]
    sc=StandardScaler().fit(raw[:len(tr)])
    x=sc.transform(raw)*.1
    for k in CHANNELS:
        x[:,ix[k][-2:]]=raw[:,ix[k][-2:]]*.5
    dv=DictVectorizer().fit([catrow(p.bank[q],'base') for q in np.unique(p.q[tr])])
    cat=dv.transform([catrow(p.bank[q],'base') for q in p.q[sub]])*.15
    tix=list(range(len(S)+len(X)))+list(range(len(names),len(names)+cat.shape[1]))
    pix=[j for j in tix if j<len(S)+len(P)+len(H) or j>=len(names)]
    cols=names+dv.get_feature_names_out().tolist()
    six=list(range(len(cols),len(cols)+sem.shape[1]))
    cols+=[f'textPC_{i}' for i in range(sem.shape[1])]
    m=sp.hstack([sp.csr_matrix(x),cat,sp.csr_matrix(sem[p.q[sub]].astype(float)*.1)],format='csr')
    assert len(cols)==len(set(cols))==m.shape[1]
    pred={};flags={};info={};weights=dict(names=np.array(cols),mean=sc.mean_,scale=sc.scale_)
    y=1-p.y[tr]
    for name in ARMS:
        k=name.removesuffix('_opp')
        if name in ARMS[:4]:ids=[pix,tix,pix+six,tix+six][ARMS.index(name)]
        else:ids=tix+six+list(ix[k][:-2] if name.endswith('_opp') else ix[k])
        keep,drop=find_dupes(m[:len(tr),ids],[cols[j] for j in ids])
        used=np.asarray(ids)[keep]
        w,b,prob,check=fit_lr(m[:len(tr),used],y,m[len(tr):,used],1.)
        weights[name+'_idx']=used;weights[name+'_w']=np.r_[b,w]
        info[name]=dict(**check,dropped=drop)
        if name not in CHANNELS:
            pred[name]=prob;continue
        base=pred[name+'_opp'];z=D[k];mask=z['ct'][te]>0
        pred[name]=np.where(mask,prob,base)
        score=m[len(tr):,used]@w+b
        pos=ix[k][-2:];active=np.isin(pos,used)
        ids=[int(np.flatnonzero(used==j)[0]) for j in pos[active]]
        for mode in ('other','rotate'):
            tag=k+'_'+mode
            if mode=='other':
                who=z['donor'][te];allowed=who>=0
                moved=allowed;alt=z['real'][np.where(allowed,who,te)]
            else:
                allowed=z['eligible'][te];moved=z['moved'][te];alt=z['fake'][te]
            delta=alt-z['real'][te]
            changed=(abs(delta)>1.e-12).any(1);ind=(abs(delta[:,active])>1.e-12).any(1)
            a=np.where(mask,expit(score+.5*delta[:,active]@w[ids]),base)
            if small:
                ref=m[len(tr):,used].toarray();ref[:,ids]=alt[:,active]*.5
                assert max(abs(np.where(mask,expit(ref@w+b),base)-a))<1e-11
            pred[tag]=a
            diff=abs(a-pred[name])>1.e-12
            assert not np.any(diff&~allowed) and not np.any(allowed&~mask)
            flags[tag]=np.packbits(np.stack([mask,allowed,moved,changed,ind,diff],axis=1),axis=1,bitorder='little')[:,0]
    np.savez_compressed(out/f'{f}_{month}_weights.npz',**weights)
    return pred,flags,info

def worker(args):
    out,f,small,edges,feat,sem=args
    p=Precise();fit,test=p.masks(f)
    te_all=p.i[test&p.A]
    data=material(p,source(edges),source(feat),f,te_all)
    _,D,_,_,peer=data
    values=defaultdict(list);checks=[]
    for month in MONTHS[:1] if small else MONTHS:
        m=np.datetime64(month,'M').astype(int)
        tr=p.i[fit&p.observed&(p.month<m)]
        te=p.i[test&p.A&(p.month==m)]
        if small:te=te[:500]
        assert p.t[tr].max()<p.t[te].min() and not set(p.u[tr])&set(p.u[te])
        scores,bits,info=cell(out,p,data,source(sem),f,month,tr,te,small)
        for key,z in scores.items():values[key].append(z)
        for key,z in bits.items():values['flag_'+key].append(z)
        values['i'].append(te)
        checks.append(dict(fold=f,month=month,train=tr,test=te,models=info))
        print(f,month,'done',flush=True)
    i=np.concatenate(values.pop('i'));idx=np.argsort(i);i=i[idx]
    if not small:assert np.array_equal(i,te_all)
    z={k:np.concatenate(x)[idx] for k,x in values.items()}
    evidence={k+'_'+n:D[k][n][i] for k in CHANNELS for n in ('ct','mixed','differs','donor','actual','real')}
    np.savez_compressed(out/f'{f}_pred.npz',i=i,peer=peer[i],y=1-p.y[i],**z)
    np.savez_compressed(out/f'{f}_evidence.npz',i=i,**evidence)
    lines(out/f'{f}_checks.jsonl',checks)
    a=[g for c in checks for g in c['models'].values()]
    return dict(n=len(i),fits=len(a),max_gradient=max(x['grad_max'] for x in a),min_change=min(x['weight_change'] for x in a))
def run(out,mode='smoke',smoke='',edges='contrast_edges01',feat='ms_full01',sem='semantic01'):
    assert mode in ('smoke','full')
    small=mode=='smoke'
    sig=dict(files={k:sha(HERE/k) for k in ['model.py','withinfit.py','within_edges.py','precise.py']},edges=edges,feat=feat,sem=sem,arms=ARMS,regularization=1.)
    check=source('contrast_verify01')
    assert read(check/'verified.json')['verified']
    checkfile(source(edges)/'status.json',read(check/'inputs.json')[str((source(edges)/'status.json').relative_to(ROOT))])
    sign(out,[source(v)/'status.json' for v in [edges,feat,sem,'contrast_verify01']]+[DOC/'同批历史差异与语义.md'])
    save(out/'settings.json',sig)
    if small:items=[worker((out,5,True,edges,feat,sem))]
    else:
        assert read(source(smoke)/'settings.json')==sig and read(source(smoke)/'verified.json')['smoke']
        with ProcessPoolExecutor(2) as pool:items=list(pool.map(worker,[(out,f,False,edges,feat,sem) for f in range(6)]))
    res=dict(smoke=small,models=sum(a['fits'] for a in items),n=sum(a['n'] for a in items),
             max_gradient=max(a['max_gradient'] for a in items),min_change=min(a['min_change'] for a in items))
    save(out/'verified.json',res);print(res)
