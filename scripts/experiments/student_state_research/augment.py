"""Same training-only design for rematched recurrence and conditional ranking."""
from common import *
from panel import REL
from precise import Precise
from model import Data,find_dupes,fit_lr,catrow
from features import edge_values,opp,X
from structure_edges import CHANNEL,bank
from structfit import PROBES,donors,tags
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from scipy.special import expit
import scipy.sparse as sp
from collections import defaultdict
PREV=('tag','path')
MATH=('operation','same_role','same_condition_role','transfer','joint')
COMP=('opportunity','total','tag_opp','tag','path_opp','path','static','exposure')+MATH
LOC=('tag','path','path_all')+MATH
ADD=('other','rotate')
def settings():
    return dict(features='ms_full01',donors='ms_donors01',edges='struct_edges01',items='catalogue02',
        files={k:sha(HERE/k) for k in ('augment.py','structfit.py','model.py','panel.py','features.py','swap.py','precise.py','structure_edges.py')})
class Augment:
    def __init__(self,p,f):
        cfg=settings();self.p=p;self.fold=f
        src=source(cfg['edges']);tab=bank(cfg['items'])
        ref=source(cfg['features']);d=Data(p,ref,source(cfg['donors']),f)
        with np.load(ref/f'fold{f}.npz') as z:rot=z['rot'];mixed=z['mixed']
        F,R,c,valid,moved=edge_values(p,src,CHANNEL,d.mu,rot,mixed,p.y)
        fit,test=p.masks(f);self.peer=d.base[:,1];self.rate=d.base[:,X.index('total')]
        hit=donors(p,p.i[test&p.A],fit,self.rate,c[:,:,1])
        self.who={**{k:d.swap[k] for k in ('tag','path','path_all')},**{k:hit[k] for k in MATH}}
        ix=d.ids('path')
        cols=[d.names[k] for k in ix]
        self.base={k:[ix.index(j) for j in d.ids(k)] for k in COMP[:6]}
        first=len(ix);oc=[f'hits:{k}:{key}' for k in CHANNEL for key in ('n','b','gap','known')]
        props=np.arange(first,first+len(oc)).tolist()
        local=[f'local:{k}:{key}' for k in CHANNEL for key in ('all','recent')]
        self.names=cols+oc+local
        self.vals=np.column_stack((d.vals[:,ix],opp(p,c).reshape(p.N,-1),F))
        xold=[2*REL.index(k)+h for k in PREV for h in (0,1)]
        oldcol=[ix.index(d.offset+j) for j in xold]
        addcol=np.arange(first+len(oc),len(self.names)).tolist()
        self.grade_pos=oldcol+addcol
        self.grades=self.vals[:,self.grade_pos]
        self.rotate=np.column_stack((d.R[:,xold],R))
        self.base['static']=list(range(first));self.base['exposure']=self.base['static']+props
        self.base['rank']=[j for j in self.base['exposure'] if j not in oldcol]
        assert self.vals.shape[1]==len(self.names)==len(set(self.names))
        assert np.array_equal(self.grades[:,:4],d.F[:,xold])
        self.channel=PREV+CHANNEL
        self.gindex={k:[self.channel.index(l) for l in v] for k,v in
                   dict(tag=('tag',),path=('path',),path_all=PREV,**{k:PROBES[k] for k in MATH}).items()}
        self.graw={k:[2*j+h for j in v for h in (0,1)] for k,v in self.gindex.items()}
        self.gpos={k:[self.grade_pos[j] for j in v] for k,v in self.graw.items()}
        prev=[REL.index(k) for k in PREV]
        self.cnt=np.column_stack((d.cnt[:,prev],c[:,:,1]))
        self.valid=np.column_stack((d.rotatable[:,prev],valid))
        self.moved=np.column_stack((d.rotmoved[:,prev],moved))
        self.cats=[d.cat['base'],d.cat['path'],{q:tags(tab[q]) for q in p.bank}]
        for k,who in self.who.items():
            a=p.i[who>=0];b=who[a];j=self.gindex[k]
            assert np.all(test[a]&fit[b]&(p.t[b]<p.t[a])&(p.u[b]!=p.u[a])&(p.q[b]==p.q[a]))
            assert np.all(np.abs(self.rate[a]-self.rate[b])<=.05) and np.array_equal(self.cnt[a][:,j],self.cnt[b][:,j])
    def design(self,tr,te,rank=False):
        sub=np.r_[tr,te];x=self.vals[sub]
        scale=StandardScaler().fit(x[:len(tr)])
        u=scale.transform(x)
        if rank:
            u*=.1;u[:,self.grade_pos]=x[:,self.grade_pos]*.5
        else:u=u.clip(-5.,5.)
        mats=[sp.csr_matrix(u)];cols=list(self.names);groups=[]
        tr_q=np.unique(self.p.q[tr])
        for cat in self.cats:
            dv=DictVectorizer().fit([cat[q] for q in tr_q])
            v=dv.transform([cat[q] for q in self.p.q[sub]])
            groups.append(list(range(len(cols),len(cols)+v.shape[1])))
            cols+=dv.get_feature_names_out().tolist()
            mats.append(v*(.15 if rank else 1.))
        assert len(cols)==len(set(cols))
        return sp.hstack(mats,format='csr'),scale,cols,groups
    def select(self,k,groups,rank=False):
        if rank:
            ix=self.base['rank']+self.gpos.get(k,[])
            cat=3
        else:
            cat=1 if k in COMP[:4] else 2 if k in COMP[4:6] else 3
            ix=self.base[k] if k not in MATH else self.base['exposure']+self.gpos[k]
        cols=ix+sum(groups[:cat],[])
        assert len(cols)==len(set(cols))
        return np.asarray(cols,dtype=np.int64)
    def available(self,te,k):
        return self.cnt[te][:,self.gindex[k]].any(1)
    def replace(self,k,mode,te,scale,used,coef,logits,fallback,rank=False):
        g=self.gindex[k];a=self.graw[k];pos=self.gpos[k]
        support=self.available(te,k)
        y=self.grades[te][:,a]
        if mode=='other':
            ix=self.who[k][te];ok=ix>=0
            x=self.grades[np.where(ok,ix,te)][:,a];move=ok
        else:
            ok=self.valid[te][:,g].any(1);move=self.moved[te][:,g].any(1);x=self.rotate[te][:,a]
        raw=(abs(y-x)>1e-12).any(1)
        if rank:b,c=x*.5,y*.5
        else:
            def norm(v):return ((v-scale.mean_[pos])/scale.scale_[pos]).clip(-5.,5.)
            b,c=norm(x),norm(y)
        delta=b-c
        yes=np.isin(pos,used)
        change=(abs(delta[:,yes])>1e-12).any(1)
        ids=[int(np.flatnonzero(used==j)[0]) for j in np.asarray(pos)[yes]]
        alt=logits+delta[:,yes]@coef[ids]
        if rank:present,other=logits,alt
        else:present,other=expit(logits),expit(alt)
        other=np.where(support,other,fallback)
        direct=np.where(support,present,fallback)
        diff=abs(other-direct)>1.e-12
        assert not np.any(ok&~support) and not np.any(move&~ok) and not np.any(raw&~ok) and not np.any(diff&~ok)
        bits=np.stack((support,ok,move,raw,change,diff),axis=1)
        return other,np.packbits(bits,bitorder='little',axis=1)[:,0],(ids,b[:,yes])
