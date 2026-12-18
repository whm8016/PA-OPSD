"""Paired loss intervals, clustered on people, templates, or both (pigeonhole); no refit."""
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import rankdata
from .io import read,rows,lines,write,sha,use
from . import SEED

def group(keys):
    return np.unique(keys,return_inverse=True)[1]

def means(x,g):
    return np.array([np.bincount(g,v)/np.bincount(g) for v in x.T]).T

def auc(y,p,keys):
    # Ranking ties counted at half. Restricted groups are first averaged by eligible positive/negative
    # pair count within each learner and then learners receive equal weight.
    index=defaultdict(list)
    for i,k in enumerate(keys):index[k].append(i)
    correct=[];sizes=[];who=[]
    for k,ii in index.items():
        good=y[ii]==1
        a=int(good.sum());n=a*(len(ii)-a)
        if not n:continue
        if len(ii)<30:
            left=p[ii][good]; right=p[ii][~good]
            diff=left[:,None,:]-right[None,:,:]
            c=((diff>0)+.5*(diff==0)).sum((0,1))
        else:
            c=rankdata(p[ii],axis=0)[good].sum(0)-a*(a+1)/2
        correct.append(c);sizes.append(n);who.append(k[0] if isinstance(k,tuple) else k)
    if not sizes:return 0,0,None
    ids=group(who)
    a=np.array([np.bincount(ids,v)/np.bincount(ids,sizes) for v in np.array(correct).T])
    return len(set(who)),sum(sizes),a.mean(1)

def draw(d,u,c,B=3000,seed=SEED):
    rng=np.random.default_rng(seed)
    m=int(u.max())+1;k=int(c.max())+1
    n=csr_matrix((np.ones(len(d)),(u,c)),shape=(m,k))
    arrays=[csr_matrix((x,(u,c)),shape=(m,k)) for x in d.T]
    peruser=means(d,u)
    user=[];cl=[];both=[]
    for t in range(0,B,100):
        b=min(100,B-t)
        w=rng.multinomial(m,np.full(m,1/m),size=b).astype(float)
        v=rng.multinomial(k,np.full(k,1/k),size=b).astype(float)
        user.append((w@peruser)/m)
        den=(n@v.T).T
        active=(den>0).astype(float)
        denom=np.maximum(den,1.)
        aw=active*w
        clk=active.sum(1); total=aw.sum(1)
        # In tiny synthetic samples a replicate can be empty; real main samples must have all draws.
        with np.errstate(invalid='ignore'):
            g=active/denom/clk[:,None]
            h=aw/denom/total[:,None]
        cl.append(np.array([((a@v.T).T*g).sum(1) for a in arrays]).T)
        both.append(np.array([((a@v.T).T*h).sum(1) for a in arrays]).T)
    out={}
    for name,lst in [('user',user),('cluster',cl),('both',both)]:
        a=np.concatenate(lst)
        assert np.isfinite(a).all(),(name,a.shape)
        out[name]=np.quantile(a,[.025,.975],axis=0).T
    return out

def compare(data,contrasts=(),B=0,restrict=True):
    arms=list(data[0]['p'])
    p=np.array([[e['p'][a] for a in arms] for e in data])
    assert np.isfinite(p).all() and np.all((p>0)&(p<1))
    y=np.array([e['y'] for e in data])
    assert set(y)=={0,1}
    u=group([e['u'] for e in data]);c=group([e['cluster'] for e in data])
    q=group([e['q'] for e in data])
    loss=-np.log(np.where(y[:,None]==1,p,1-p))
    brier=(p-y[:,None])**2
    def fmt(x):return dict(zip(arms,x.tolist()))
    result=dict(n=len(data),people=int(u.max()+1),clusters=int(c.max()+1),items=int(q.max()+1),positive=float(y.mean()),
                loss=fmt(means(loss,u).mean(0)),event=fmt(loss.mean(0)),brier=fmt(means(brier,u).mean(0)),auc={})
    gs={'user':u,'question':q,'tied':list(zip(u,[e['t'] for e in data]))}
    if restrict:gs['cell']=list(zip(u,[e['fold'] for e in data]))
    for name,keys in gs.items():
        n,npairs,val=auc(y,p,keys)
        result['auc'][name]=dict(eligible=n,pairs=npairs,value=fmt(val) if n else {})
    if not contrasts:return result
    diff=np.stack([loss[:,arms.index(l)]-loss[:,arms.index(r)] for l,r in contrasts],1)
    users=means(diff,u)
    ci=draw(diff,u,c,B) if B else {}
    # Delete the individual most influential template by actual leave-one-out recomputation.
    n=csr_matrix((np.ones(len(u)),(u,c))).toarray()
    tot=n.sum(axis=1,keepdims=True)
    den=tot-n
    result['delta']={}
    for j,(l,r) in enumerate(contrasts):
        vals=users[:,j];pt=float(vals.mean())
        a=csr_matrix((diff[:,j],(u,c))).toarray()
        jack=((a.sum(1,keepdims=True)-a)/np.maximum(1,den)).sum(0)/(den>0).sum(0)
        idx=int(np.argmax(abs(jack-pt)))
        result['delta'][l+'-'+r]=dict(point=pt,win=int((vals<-1e-12).sum()),lose=int((vals>1e-12).sum()),
                changed=int((np.abs(diff[:,j])>1e-12).sum()),most_influential=data[np.flatnonzero(c==idx)[0]]['cluster'],
                jack=[float(jack.min()),float(jack.max())],**{k:v[j].tolist() for k,v in ci.items()})
    return result

def run(out,folder):
    data=rows(use(folder,'predictions.jsonl'))
    assert len(data)==len({e['i'] for e in data})==8851
    contrasts=[('M',k) for k in ['Q','D','H','B','W','T']]+[('Q','T'),('T','W')]
    stats=compare(data,contrasts,4000)
    assert abs(stats['loss']['W']-.51952)<1e-5
    print('Loss',stats['loss'])
    print('primary',stats['delta']['M-Q'],stats['delta']['M-D'])
    print('AUC',stats['auc'])
    write(out/'results.json',stats)
    subs={}
    for k in ['coded','support','changed','rotated','contrast']:
        sub=[e for e in data if e[k]]
        if sub:subs[k]=compare(sub,contrasts)
    write(out/'subsets.json',subs)
    lines(out/'samples.jsonl',[{k:v for k,v in e.items() if k!='p'} for e in data])
    write(out/'checks.json',dict(B=4000,seed=SEED,source=sha(use(folder,'predictions.jsonl')),
         primary=all(stats['delta'][key][unit][1]<0 for key in ['M-Q','M-D'] for unit in ['user','cluster'])
            and stats['loss']['M']<=stats['loss']['W']))
