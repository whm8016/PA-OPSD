"""Fixed first-attempt panel, new static mathematics, matched opportunities and no person-level diagnoses."""
from common import *
from precise import Precise
from structure_edges import bank,CHANNEL
from features import edge_values,opp,X
from model import Data,find_dupes,fit_lr,catrow
from concurrent.futures import ProcessPoolExecutor
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from scipy.special import expit
import scipy.sparse as sp
from collections import defaultdict
PROBES={k:(k,) for k in CHANNEL}
PROBES['joint']=CHANNEL
MAIN=['operation','same_role','same_condition_role','transfer']

def tags(v):
    m=v['math']
    if not m:return {}
    values=[('op',m['op']),('context',m['context_group']),('condition',m['condition']),('goal',m['goal_key'] or 'multiple')]
    common=set.intersection(*(set(s['steps']) for s in m['strategies']))
    return {'math:'+k+':'+z:1. for k,z in values+[('step',s) for s in sorted(common)]}

def donors(p,indices,fit,rate,cnt):
    block=defaultdict(list)
    for j in p.i[fit&p.observed]:block[p.q[j]].append(j)
    pool={k:np.asarray(v) for k,v in block.items()}
    groups={k:[CHANNEL.index(name) for name in v] for k,v in PROBES.items()}
    picks={k:np.full(p.N,-1,np.int32) for k in groups}
    for i in indices:
        if cnt[i,0]==0 or p.q[i] not in pool:continue
        ref=pool[p.q[i]];gap=np.abs(rate[ref]-rate[i]);ok=(gap<=.05)&(p.t[ref]<p.t[i])
        ref=ref[ok];gap=gap[ok]
        if not len(ref):continue
        ref=ref[np.lexsort((ref,-p.t[ref],gap))]
        eq=cnt[ref]==cnt[i]
        for name,which in groups.items():
            if not cnt[i,which].sum():continue
            h=np.flatnonzero(eq[:,which].all(1))
            if len(h):picks[name][i]=ref[h[0]]
    for k,pick in picks.items():
        a=p.i[pick>=0];b=pick[a];c=groups[k]
        assert np.all((p.t[b]<p.t[a])&fit[b]&(p.q[a]==p.q[b])&(p.u[a]!=p.u[b]))
        assert np.array_equal(cnt[a][:,c],cnt[b][:,c]) and np.all(abs(rate[b]-rate[a])<=.05)
    return picks

class Matrix:
    def __init__(self,f,p,tab,src,ref,donor):
        d=Data(p,ref,donor,f)
        with np.load(ref/f'fold{f}.npz') as z:rot=z['rot'];mixed=z['mixed']
        self.F,self.R,c,valid,moved=edge_values(p,src,CHANNEL,d.mu,rot,mixed,p.y)
        self.cnt=c[:,:,1];self.valid=valid;self.moved=moved;self.p=p
        fit,test=p.masks(f);self.peer=d.base[:,1]
        self.who=donors(p,p.i[test&p.A],fit,d.base[:,X.index('total')],self.cnt)
        ix=d.ids('path')
        self.base=d.vals[:,ix];self.names=[d.names[k] for k in ix]
        self.raw=[j for j,h in enumerate(ix) if h>=d.offset]
        self.ex=opp(p,c).reshape(p.N,-1)
        self.opnames=['exp:'+k+':'+z for k in CHANNEL for z in ('event','batches','gap','known')]
        self.categories=[{q:catrow(x,'base')|catrow(x,'path') for q,x in p.bank.items()},{q:tags(tab[q]) for q in p.bank}]

    def material(self,tr,te):
        p=self.p;sub=np.r_[tr,te]
        raw=np.column_stack([self.base,self.ex])
        sc=StandardScaler().fit(raw[tr]);u=sc.transform(raw[sub])*.1
        u[:,self.raw]=raw[sub][:,self.raw]*.5
        o=self.base.shape[1];xs=[sp.csr_matrix(u[:,:o])]
        names=list(self.names)
        for cat in self.categories:
            vec=DictVectorizer().fit([cat[q] for q in np.unique(p.q[tr])])
            words=vec.get_feature_names_out().tolist()
            # Match model.setup's separate base-then-route vectorizers before duplicate pruning.
            # Features identical on training rows need not agree on as-yet unseen item variants.
            order=sorted(range(len(words)),key=lambda j:(words[j].startswith('route:'),words[j]))
            xs.append(vec.transform([cat[q] for q in p.q[sub]])[:,order]*.15)
            names+=[words[j] for j in order]
        xs.append(sp.csr_matrix(u[:,o:]))
        names+=self.opnames
        assert len(set(names))==len(names)
        mat=sp.hstack(xs,format='csr')
        assert mat.shape[1]==len(names)
        stops=np.cumsum([a.shape[1] for a in xs])
        return mat,names,stops,sc

def cell(out,f,d,tr,te,month,smoke):
    p=d.p;y=1-p.y
    M,names,stops,sc=d.material(tr,te)
    meta={};result={};mask={}
    params=dict(names=np.asarray(names),mean=sc.mean_,scale=sc.scale_)
    def fit(key,mat,nms):
        keep,drop=find_dupes(mat[:len(tr)],nms)
        train=mat[:len(tr),keep];test=mat[len(tr):,keep]
        w,b,pred,check=fit_lr(train,y[tr],test,1.)
        weights=np.zeros(mat.shape[1]);weights[keep]=w
        params[key]=np.r_[b,weights]
        meta[key]=dict(dropped=drop,**check)
        return pred,weights,mat[len(tr):]@weights+b
    for key,k in [('route',1),('static',2),('exposure',3)]:
        result[key],_,_=fit(key,M[:,:stops[k]],names[:stops[k]])
    for k,vs in PROBES.items():
        js=[CHANNEL.index(v) for v in vs]
        gg=[2*j+i for j in js for i in [0,1]]
        ext=d.F[np.r_[tr,te]][:,gg]*.5
        nms=names+['personal:'+v+':'+h for v in vs for h in ('all','recent')]
        X0=sp.hstack([M,sp.csr_matrix(ext)],format='csr')
        pred,w,score=fit(k,X0,nms)
        usable=(d.cnt[te][:,js]>0).any(1)
        result[k]=np.where(usable,pred,result['exposure'])
        W=w[len(names):]
        my=d.F[te][:,gg]
        for kind in ('other','rotate'):
            other=kind=='other'
            lab=k+'_'+kind
            v=d.who[k][te]
            allowed=(v>=0) if other else d.valid[te][:,js].any(1)
            changed=allowed if other else d.moved[te][:,js].any(1)
            alt=(d.F[np.where(allowed,v,te)] if other else d.R[te])[:,gg]
            val=np.where(usable,expit(score+(alt-my)@W*.5),result['exposure'])
            assert np.allclose(val[~allowed],result[k][~allowed],rtol=0,atol=1.e-12)
            if smoke:
                direct=expit(M[len(tr):]@w[:len(names)]+alt@W*.5+params[k][0])
                assert np.max(abs(val-np.where(usable,direct,result['exposure'])))<1.e-11
            actual=np.any(abs(alt-my)>1.e-12,axis=1)
            diff=abs(val-result[k])>1.e-12
            assert not np.any(diff&~allowed)
            mask[lab]=np.packbits(np.stack([usable,allowed,changed,actual,actual,diff],axis=1),bitorder='little',axis=1)[:,0]
            result[lab]=val
    np.savez_compressed(out/f'{f}_{month}_weights.npz',**params)
    return result,mask,meta

def worker(args):
    out,smoke,f,edge,feat,sw=args
    p=Precise();root=source(edge)
    tab=bank(read(root/'summary.json')['cat'])
    fit,test=p.masks(f)
    d=Matrix(f,p,tab,root,source(feat),source(sw))
    groups=defaultdict(list);flags=defaultdict(list)
    meta=[];ids=[]
    for month in (MONTHS[:1] if smoke else MONTHS):
        m=np.datetime64(month,'M').astype(int)
        tr=p.i[fit&p.observed&(p.month<m)]
        te=p.i[test&p.A&(p.month==m)]
        if smoke:tr=tr[::4];te=te[:350]
        assert p.t[tr].max()<p.t[te].min() and not set(p.u[tr])&set(p.u[te])
        preds,masks,checks=cell(out,f,d,tr,te,month,smoke)
        for k,v in preds.items():groups[k].append(v)
        for k,v in masks.items():flags[k].append(v)
        ids.append(te)
        meta.append(dict(f=f,month=month,tr=tr,te=te,checks=checks))
        print(f,month,len(te),flush=True)
    lines(out/f'{f}_checks.jsonl',meta)
    a=np.concatenate(ids);ix=np.argsort(a);a=a[ix]
    if not smoke:assert np.array_equal(a,p.i[p.A&test])
    np.savez_compressed(out/f'{f}_pred.npz',i=a,y=1-p.y[a],peer=d.peer[a],**{k:np.concatenate(v)[ix] for k,v in groups.items()})
    np.savez_compressed(out/f'{f}_flags.npz',i=a,**{k:np.concatenate(v)[ix] for k,v in flags.items()})
    np.savez_compressed(out/f'{f}_donors.npz',i=a,**{k:v[a] for k,v in d.who.items()})
    return dict(f=f,n=len(a),models=sum(len(z['checks']) for z in meta),grad=max(g['grad_max'] for z in meta for g in z['checks'].values()),
                update=min(g['weight_change'] for z in meta for g in z['checks'].values()))

def run(out,mode='smoke',ref='',edge='struct_edges01',feat='ms_full01',sw='ms_donors01'):
    assert mode in ('smoke','full') and read(source(sw)/'settings.json')['folder']==feat
    signature=dict(edge=edge,feat=feat,sw=sw,main=MAIN,probes=PROBES,code={k:sha(HERE/k) for k in ['lookup.py','features.py','model.py','panel.py','structfit.py','structure_edges.py','precise.py','swap.py']})
    save(out/'settings.json',signature)
    sign(out,[source(k)/'status.json' for k in [edge,feat,sw]]+[DOC/'迁移与换队列约定.md'])
    if mode=='smoke':data=[worker((out,True,0,edge,feat,sw))]
    else:
        assert read(source(ref)/'verified.json')['smoke'] and read(source(ref)/'settings.json')==read(out/'settings.json')
        with ProcessPoolExecutor(2) as pool:data=list(pool.map(worker,[(out,False,f,edge,feat,sw) for f in range(6)]))
    lines(out/'samples.jsonl',data)
    z=dict(smoke=mode=='smoke',models=sum(v['models'] for v in data),n=sum(v['n'] for v in data),max_gradient=max(v['grad'] for v in data),min_change=min(v['update'] for v in data))
    save(out/'verified.json',z);print(z)
