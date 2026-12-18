"""One frozen design, nested opportunity/grade contrasts and matched equal-size probes."""
from common import *
from panel import Panel,REL
from features import X,P,H,A,S
from swap import GROUPS,SINGLE
import scipy.sparse as sp
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from collections import OrderedDict
import warnings

LAYERS=('tag','path','op','cond','goal')
MATCH=('tag','path','content','op','cond_one','goal_one')
CATS=('base','path','op','cond','goal')
def design():
    # (static additions, accumulated opportunities, outcome blocks, recent increment, fallback)
    spec=OrderedDict()
    spec['opportunity']=(('base',),(),(),None,None)
    spec['total']=(('base',),(),(),None,None)
    groups=[];cat=['base']
    for layer in LAYERS:
        op=tuple(groups+list(SINGLE[layer]))
        if layer!='tag':cat.append(layer)
        a=layer+'_opp'
        spec[a]=(tuple(cat),op,tuple(groups),None,None)
        groups=list(op)
        spec[layer]=(tuple(cat),op,op,layer,a)
    extra=tuple(groups+['content'])
    spec['common']=(tuple(cat),extra,(),None,None)
    for name in MATCH:
        spec['only_'+name]=(tuple(cat),extra,SINGLE[name],name,'common')
    return spec
SPEC=design()
def catrow(x,tag):
    if tag=='base':return {'top:'+x['tags'][0]:1.,'last:'+x['last']:1.}
    if tag=='path':return {'route:'+a:1. for a in x['paths']}
    if x['partial'] or not x['math']:return {}
    return {tag+':'+x['math'][{'op':'operation','cond':'condition','goal':'goal'}[tag]]:1.}
def find_dupes(mat,names):
    """Drop exact duplicate nonzero train columns once in base-to-extension order, and zero columns."""
    c=mat.tocsc();c.eliminate_zeros();c.sort_indices()
    keep=[];hashes={};removed={}
    for j,name in enumerate(names):
        a,b=c.indptr[j:j+2]
        if a==b:removed[name]='empty';continue
        h=hashlib.blake2b(c.indices[a:b].tobytes()+c.data[a:b].tobytes(),digest_size=16).digest()
        if h in hashes:removed[name]=hashes[h];continue
        hashes[h]=name;keep.append(j)
    return np.asarray(keep),removed

def fit_lr(train,y,test,C):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=FutureWarning)
        lr=LogisticRegression(C=C,tol=1.e-8,max_iter=750,solver='lbfgs')
        lr.fit(train,y)
    w=lr.coef_[0];bias=lr.intercept_[0]
    h=train@w+bias
    err=expit(h)-y
    grad=np.r_[train.T@err+w/C,err.sum()]/len(y)
    grad0=np.r_[train.T@(.5-y),(.5-y).sum()]/len(y)
    p=lr.predict_proba(test)[:,1]
    exact=float(abs(expit(test@w+bias)-p).max())
    obj=float((np.logaddexp(0,h)-h*y).mean()+w@w/(2*len(y)*C))
    info=dict(loss0=float(np.log(2)),objective=obj,grad0_max=float(np.max(abs(grad0))),
       grad_max=float(np.max(abs(grad))),steps=int(lr.n_iter_[0]),weight_change=float(np.linalg.norm(w)),bias=bias,
       max_err=exact,features=len(w),class0=int((y==0).sum()),class1=int(y.sum()))
    assert (0<info['steps']<750 and info['grad0_max']>0 and info['grad_max']<2e-5 and exact<1e-10 and
            info['weight_change']>0 and obj<np.log(2) and (p>0).all() and (p<1).all()),info
    return w,bias,p,info

class Data:
    def __init__(self,p,fr,sr,f):
        self.panel=p;self.fold=f
        with np.load(fr/f'fold{f}.npz') as a:
            base=a['base'];F=a['F'];self.R=a['R'];self.mu=a['mu']
        with np.load(fr/'static0.npz') as a:
            public=a['public'];opp=a['opp'];self.cnt=a['counts'][:,:,1];self.rotatable=a['valid'];self.rotmoved=a['moved']
        with np.load(sr/f'fold{f}.npz') as a:self.swap={k:a[k] for k in GROUPS}
        self.F=F;self.base=base
        self.names=list(S)+list(X)
        self.names+=['own_'+k+'_'+z for k in REL for z in ['n','b','dt','seen']]
        self.names+=[k+'_'+z for k in REL for z in ['r','recent']]
        assert len(self.names)==len(set(self.names))
        self.vals=np.column_stack((public,base,opp.reshape(len(F),-1),F))
        self.offset=len(self.names)-F.shape[1]
        self.cat={g:{q:catrow(v,g) for q,v in p.bank.items()} for g in CATS}
    def ids(self,name):
        cat,exposures,personal,stage,back=SPEC[name]
        names=list(S)+list(P)+list(H)
        if name!='opportunity':names+=list(A)
        names+=['own_'+k+'_'+z for k in exposures for z in ('n','b','dt','seen')]
        names+=[k+'_'+z for k in personal for z in ('r','recent')]
        return [self.names.index(x) for x in names]

def setup(data,tr,te,task):
    t=task=='A';sc=StandardScaler().fit(data.vals[tr])
    v=sc.transform(data.vals[np.r_[tr,te]])
    if t:
        v*=.1
        v[:,data.offset:]=data.vals[np.r_[tr,te],data.offset:]*.5
    else:v=v.clip(-5,5)
    num=sp.csr_matrix(v)
    q=data.panel.q;cats=[];names=list(data.names);ix={}
    for k in CATS:
        dv=DictVectorizer()
        z=data.cat[k]
        # Vocabulary built from training items alone.
        dv.fit([z[r] for r in np.unique(q[tr])])
        mat=dv.transform([z[r] for r in q[np.r_[tr,te]]])
        words=list(dv.get_feature_names_out())
        ix[k]=list(range(len(names),len(names)+len(words)));names+=words
        cats.append(mat*(.15 if t else 1.))
    allx=sp.hstack([num]+cats,format='csr')
    assert len(names)==allx.shape[1] and len(set(names))==len(names)
    # The drop criterion is derived on training rows only. Apply within each nested design, in column order.
    return allx[:len(tr)],allx[len(tr):],sc,ix,names

def alter(data,key,te,sc,task,idx,w,logit,main,eligible,other):
    """Predict with frozen weights by a local logit difference. Do not change the historical truth."""
    js=[REL.index(x) for x in GROUPS[key]]
    c=np.array([2*j+t for j in js for t in (0,1)])
    pos=data.offset+c
    raw=data.F[te][:,c]
    if other:
        who=data.swap[key][te]
        available=who>=0
        ids=np.where(available,who,te)
        replacement=data.F[ids][:,c]
        moved=available
    else:
        available=data.rotatable[te][:,js].any(1)
        replacement=data.R[te][:,c]
        moved=data.rotmoved[te][:,js].any(1)
    supported=(data.cnt[te][:,js]>0).any(1)&eligible
    available&=eligible
    moved&=eligible
    dr=(np.abs(raw-replacement)>1.e-12).any(1)&eligible
    if task=='A':a=raw*.5;b=replacement*.5
    else:
        a=((raw-sc.mean_[pos])/sc.scale_[pos]).clip(-5,5)
        b=((replacement-sc.mean_[pos])/sc.scale_[pos]).clip(-5,5)
    mp={k:j for j,k in enumerate(idx)}
    used=np.array([q in mp for q in pos])
    change=(b-a)[:,used]
    ww=np.array([w[mp[j]] for j in pos[used]])
    dz=(abs(change)>1.e-12).any(1)&eligible
    pred=np.where(eligible,expit(logit+change@ww),main)
    dp=np.abs(pred-main)>1e-12
    assert not np.any(available&~supported) and not np.any(dr&~available)
    assert np.allclose(pred[~available],main[~available],atol=1e-12,rtol=0)
    flags=np.column_stack([supported,available,moved,dr,dz,dp])
    return pred,np.packbits(flags,axis=1,bitorder='little').ravel(),(pos[used],b[:,used])
