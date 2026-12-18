"""Frozen rows and label-independent relations. Current rows are query-only and never update state."""
from common import *
from scipy.sparse import csr_matrix
from collections import defaultdict
from itertools import groupby

REL=('tag','path','content','op','cond','goal','changed','moved','many','across','otherctx')
# op / cond / goal refer to the first-step legacy manual proxy, not true step labels.
def en(x):return np.unique(x,return_inverse=True)[1].astype(np.int32)
def time_idx(t):return np.asarray(t,dtype='datetime64[s]').astype('int64')

class Panel:
    def __init__(self,folder='lock01',labels=True):
        self.lock=l=source(folder)
        people=self.people=list(rows(l/'people.jsonl'))
        bank=self.bank={int(e['q']):e for e in rows(l/'bank.jsonl')}
        ev=list(rows(l/'events.jsonl'))
        self.n=n=len(ev)
        self.N=N=n+len(people)
        self.i=np.arange(N,dtype=np.int32)
        self.active=np.array([e['first'] for e in ev]+[True]*len(people))
        self.observed=self.active&(self.i<n)
        self.current=self.i>=n
        self.q=np.array([int(e['q']) for e in ev+people],np.int32)
        self.u=np.array([e['u'] for e in ev+people],np.int32)
        self.t=time_idx([e['t'] for e in ev+people])
        self.month=np.asarray(self.t,dtype='datetime64[s]').astype('datetime64[M]').astype(int)
        self.day=self.t//86400
        self.fold=np.array([e['fold'] for e in ev+people],np.int8)
        self.cluster=en([bank[q]['cluster'] for q in self.q])
        self.tag=en([bank[q]['last'] for q in self.q])
        self.top=en([bank[q]['tags'][0] for q in self.q])
        self.coded=np.array([bool(bank[q]['math']) for q in self.q])
        self.eligible=self.coded&~np.array([bank[q]['partial'] for q in self.q])
        self.batches=en(self.u.astype(np.int64)*10**10+self.t)
        self.groups=[self.active_ids(u) for u in range(1,len(people)+1)]
        self.first=self.i[self.observed]
        self.order=np.lexsort((self.i,self.t))
        self.A=np.zeros(N,bool);self.A[[r['i'] for r in rows(l/'A.jsonl')]]=True
        self.Bpool=np.zeros(N,bool);self.Bpool[[r['i'] for r in rows(l/'B_fit_pool.jsonl')]]=True
        self.Banchor=np.zeros(N,bool);self.Banchor[[r['i'] for r in rows(l/'B.jsonl')]]=True
        self.y=None
        if labels:
            self.y=np.full(N,-1,dtype=np.int8)
            for r in rows(l/'outcomes_A.jsonl'):self.y[r['i']]=1-r['miss']
            assert (self.y[:n]>=0).all()
        self.folds=list(rows(l/'folds.jsonl'))

    def active_ids(self,u):
        ids=np.r_[self.i[(u-1)*199:u*199],np.int32(self.n+u-1)]
        return ids[self.active[ids]]
    def supervision(self,task):
        # Reached only after feature creation. B outcomes are never used in panel features.
        if task=='A':return self.observed,self.A,1-self.y,self.t,self.cluster
        assert task=='B'
        y=np.full(self.N,-1,np.int8);reveal=np.full(self.N,2**60,np.int64)
        dst=np.full(self.N,-1,np.int32)
        for z in rows(self.lock/'outcomes_B.jsonl'):
            if not z['observed']:continue
            i,j=z['i'],z['next_i']
            y[i]=z['miss'];dst[i]=self.cluster[j];reveal[i]=self.t[j]
            assert self.y[i]==0 and self.y[j]==1-y[i] and self.t[i]<self.t[j]
        return self.Bpool&(y>=0),self.Banchor&(y>=0),y,reveal,dst
    def masks(self,f):
        fit=np.isin(self.u,self.folds[f]['fit'])
        test=np.isin(self.u,self.folds[f]['test'])
        assert not np.any(fit&test)
        assert (self.u[fit]<=420).all()
        return fit,test

def opdata(bank):
    values={}
    for q,x in bank.items():
        m=x['math'] if not x['partial'] else None
        values[q]=['','',''] if m is None else [m['operation'],m['condition'],m['goal']]
    return values

def membership(strings):
    ids={}
    r=[];c=[]
    for row,keys in enumerate(strings):
        for k in keys:
            r.append(row);c.append(ids.setdefault(k,len(ids)))
    return csr_matrix((np.ones(len(c),np.int8),(r,c)),shape=(len(strings),len(ids)))

def paths(panel):
    # The sparse, question-only matrices are looked up by ID. No target outcome or endpoint enters.
    seq=[panel.bank.get(i,{}).get('paths',[]) for i in range(max(panel.bank)+1)]
    return [membership(seq),membership([[x for x in p if x.split(' > ')[0] in CONTENT] for p in seq])]

def matrices(panel,ids,pm,code):
    q=panel.q[ids]
    a=pm[0][q];b=pm[1][q]
    eq=lambda v:v[:,None]==v[None,:]
    common=(a@a.T).toarray()>0
    content=(b@b.T).toarray()>0
    tag=eq(panel.tag[ids])
    op,cond,goal=np.array([code[x] for x in q]).T
    good=op!=''
    same=eq(op)&good[:,None]&good[None,:]
    keep=same&eq(cond)
    multi=(goal=='many')
    many=keep&(multi[:,None]|multi[None,:])
    single=keep&~many
    match=single&eq(goal)
    valid=(panel.t[ids,None]>panel.t[None,ids])&~eq(panel.cluster[ids])&panel.observed[None,ids]
    masks=(tag, common,content,same,keep,match,single&~eq(goal),same&~eq(cond),many,common&~tag,match&~content)
    return {k:m&valid for k,m in zip(REL,masks,strict=True)}

def edges(panel,pm,code,groups=None,relation_fn=matrices):
    rows_=defaultdict(list);cols=defaultdict(list)
    for ids in (groups if groups is not None else panel.groups):
        for name,mask in relation_fn(panel,ids,pm,code).items():
            a,b=np.nonzero(mask)
            rows_[name].append(ids[a]);cols[name].append(ids[b])
    for key in rows_:
        r=np.concatenate(rows_[key])
        c=np.concatenate(cols[key])
        assert np.all(panel.t[c]<panel.t[r]) and np.all(panel.u[c]==panel.u[r])
        assert np.all(panel.cluster[c]!=panel.cluster[r]) and np.all(panel.observed[c])
        yield key,r,c

def summarize_edges(p,r,c):
    # Represent each related batch by its mean. The latest three eligible batches are averaged separately.
    n=p.N
    out=np.zeros((n,3),np.int32);out[:,2]=-1
    if not len(r):return np.empty(0),np.empty(0),out
    assert not (np.diff(r.astype('int64')*n+c)==0).any()
    start=np.flatnonzero(np.r_[True,(r[1:]!=r[:-1])|(p.t[c[1:]]!=p.t[c[:-1]])])
    g=r[start];nb=np.diff(np.r_[start,len(r)])
    last=np.r_[g[1:]!=g[:-1],True]
    counts=np.bincount(g,minlength=n)
    out[:,0]=np.bincount(r,minlength=n)
    out[:,1]=counts
    out[g[last],2]=c[start[last]]
    recent=np.r_[g[:-3]!=g[3:],np.ones(min(3,len(g)),bool)]
    w=1/(nb*(counts[g]+4))
    v=recent/(nb*(np.minimum(counts[g],3)+3))
    return np.repeat(w,nb),np.repeat(v,nb),out

def store_edges(out,p,iterator):
    infos={};stats={}
    for k,r,c in iterator:
        w,v,z=summarize_edges(p,r,c)
        # Sources are in original position order within user and timestamp.
        np.savez_compressed(out/(k+'.npz'),r=r,c=c,w=w,v=v,counts=z)
        assert np.allclose(np.bincount(r,w,minlength=p.N),z[:,1]/(z[:,1]+4))
        assert np.allclose(np.bincount(r,v,minlength=p.N),np.minimum(z[:,1],3)/(np.minimum(z[:,1],3)+3))
        n=int((z[:,0]>0).sum())
        stats[k]=dict(edges=len(c),rows=n)
        print(k,len(c),n,flush=True)
        infos[k]=z
    return infos,stats

def run(out,lock='lock01'):
    p=Panel(lock,labels=False)
    sign(out,[p.lock/f for f in ('events.jsonl','people.jsonl','bank.jsonl','folds.jsonl','A.jsonl','B.jsonl')])
    assert p.y is None
    pm=paths(p);code=opdata(p.bank)
    infos,stats=store_edges(out,p,edges(p,pm,code))
    assert (infos['cond'][:,0]+infos['moved'][:,0]==infos['op'][:,0]).all()
    assert (infos['goal'][:,0]+infos['changed'][:,0]+infos['many'][:,0]==infos['cond'][:,0]).all()
    save(out/'summary.json',dict(roots=sorted(CONTENT),channels=stats,eligibility='previous first-attempt batches, different cluster, no same time, six partial excluded',labels_read=False))
    ids=p.i[p.active]
    np.savez_compressed(out/'samples.npz',i=ids,q=p.q[ids],u=p.u[ids],t=p.t[ids],**{k:z[ids] for k,z in infos.items()})
