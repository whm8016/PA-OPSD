"""Offline replay of existing scores. The scorer is never called here."""
from .pack import *
from ..time_binding.freeze_eval import archive
from ..harness.cross_scores import KEYS,vector
from collections import defaultdict
import numpy as np
from scipy.stats import t as student

def bounds(points,weight):
    # Entries for identical replies share one outcome. Sum weights before bounding.
    grouped=defaultdict(float);seen={}
    for x,w in zip(points,weight,strict=True):
        k=x['id'],x['digest']
        assert seen.setdefault(k,x['score'])==x['score']
        grouped[k]+=w
    vals=np.zeros((2,6))
    for k,w in grouped.items():
        v=vector(seen[k])
        if v is None:
            vals[0]+=min(w,5*w);vals[1]+=max(w,5*w)
        else:vals+=w*v
    return vals

def match(rows,style,control):
    by=defaultdict(list)
    for x in rows:
        if x['role'] in (style,control):by[x['id']].append(x)
    support=[];obs=[]
    for g in by.values():
        if len(set(x['role'] for x in g))!=2:continue
        counts=Counter(x['role'] for x in g)
        w=[(1 if x['role']==style else -1)/counts[x['role']] for x in g]
        assert abs(sum(w))<1e-8
        d=bounds(g,w)
        obs.append(dict(number=g[0]['number'],q=g[0]['q'],counts=dict(counts),missing=sum(x['score'] is None for x in g),
            bounds=d.tolist(),sources={k:[x['sources'] for x in g if x['role']==k] for k in counts}))
        support.extend(g)
    return obs,support

def clustered(obs):
    if not obs:return None
    q,idx=np.unique([x['q'] for x in obs],return_inverse=True)
    n=len(q);v=np.array([x['bounds'] for x in obs])
    sums=np.zeros((n,2,6));np.add.at(sums,idx,v)
    weights=np.random.default_rng(1216).multinomial(n,[1/n]*n,20000)
    b=((weights@sums.reshape(n,-1))/(weights@np.bincount(idx))[:,None]).reshape(-1,2,6)
    return dict(n=len(obs),questions=n,bounds=v.mean(0).tolist(),ci=[np.quantile(b[:,i],p,axis=0).tolist() for i,p in enumerate([.025,.975])],
        win=int(sum(v[:,0,4]>1e-8)),loss=int(sum(v[:,1,4]<-1e-8)),missing=sum(x['missing'] for x in obs))

def fixed_effects(rows,treatment):
    # Weighted projection onto student and model indicators, followed by FWL.
    # Students have equal total weight. Each exact reply has unit share within student.
    if not rows:return None
    people=Counter(x['id'] for x in rows)
    expanded=[(x,s,1./(len(x['sources'])*people[x['id']])) for x in rows for s in x['sources']]
    wt=np.array([w for x,s,w in expanded]);N=len(wt)
    d=np.array([x['role']==treatment for x,s,w in expanded],float)
    ids=np.array([x['id'] for x,s,w in expanded]);ms=np.array([s for x,s,w in expanded])
    q=np.array([x['q'] for x,s,w in expanded])
    def design(a):return np.equal.outer(a,np.unique(a)).astype(float)
    base=np.column_stack([design(ids),design(ms)])
    root=np.sqrt(wt)
    fitted=base@np.linalg.lstsq(root[:,None]*base,d*root,rcond=1e-9)[0]
    residual=d-fitted
    den=(residual*wt)@d
    if den<1e-8:return dict(identified=False)
    alpha=wt*residual/den
    assert np.max(np.abs(base.T@alpha))<1e-8 and abs(alpha@d-1)<1e-9
    orig=[x for x,s,w in expanded]
    result=bounds(orig,alpha)
    design_full=np.column_stack((base,d));rank=np.linalg.matrix_rank(design_full)
    raw=np.array([vector(x['score']) if x['score'] is not None else np.full(6,3.) for x in orig])
    coef=np.linalg.lstsq(design_full*root[:,None],raw*root[:,None],rcond=1e-9)[0]
    assert np.allclose(coef[-1],result.mean(axis=0))
    # Compute robust errors separately for each endpoint. The endpoints use opposing
    # assignments to the same missing outcome, depending on its combined influence.
    cluster=design(q);G=cluster.shape[1]
    agg=Counter()
    for x,w in zip(orig,alpha):agg[x['id'],x['digest']]+=w
    ses=[];outer=[]
    for i in (0,1):
        y=raw.copy()
        for j,x in enumerate(orig):
            if x['score'] is None:y[j,:]=1 if (agg[x['id'],x['digest']]>0)==(i==0) else 5
        co=np.linalg.lstsq(design_full*root[:,None],y*root[:,None],rcond=1e-9)[0]
        assert np.allclose(co[-1],result[i])
        if G>1 and N>rank:
            influences=cluster.T@(alpha[:,None]*(y-design_full@co))
            se=np.sqrt((influences**2).sum(0)*G/(G-1)*(N-1)/(N-rank))
            ses.append(se.tolist())
            outer.append((co[-1]+(2*i-1)*student.ppf(.975,G-1)*se).tolist())
    return dict(identified=True,n=len(people),questions=G,sources=len(set(ms)),replies=len(rows),expanded=N,
        rank=int(rank),bounds=result.tolist(),se=ses,ci=outer,max_student_weight=float(np.max(design(ids).T@np.abs(alpha))*.5))

def report(rows,a,b):
    obs,g=match(rows,a,b)
    if not obs:return {'obs':[]}
    source=sorted({s for x in g for s in x['sources']})
    leave={}
    for omit in source:
        rest=[dict(x,sources=[s for s in x['sources'] if s!=omit]) for x in g if x['sources']!=[omit]]
        y,k=match(rest,a,b)
        obj=fixed_effects(k,a)
        leave[omit]=dict(n=len(y),raw=np.mean([x['bounds'] for x in y],axis=0)[:,4].tolist() if y else None,
            adjusted=[r[4] for r in obj['bounds']] if obj and obj['identified'] else None)
    return dict(obs=obs,paired=clustered(obs),adjusted=fixed_effects(g,a),leave=leave)

def run(out):
    out.mkdir();f=BASE/'freeze01'
    assert verify(f)['source']==sha(BASE/'pack01/done.json')
    assert verify(BASE/'pack01')['plan']==sha(BASE/'预案.md')
    rows=read(f/'frozen.jsonl')
    known,anchor,_,pr=archive()
    assert pr==load(TB/'content_archive01/done.json')['protocol']
    assert [x['id'] for x in anchor]==pr['ids']
    assert len({(x['id'],x['digest']) for x in rows})==len(rows)
    for x in rows:
        assert key(x['text'])==x['digest'] and x['id']==pr['ids'][x['number']-1]
        x['origin'],x['score']=known[(x['id'],x['text'])]
        vector(x['score'])
    write(out/'scored.jsonl',rows)
    summary={}
    for k in (False,True):
        g=[x for x in rows if x['possible']==k]
        for a,b in [('direct','number'),('implicit','number'),('direct','implicit')]:
            name=f'{int(k)}_{a}_{b}'
            res=report(g,a,b)
            summary[name]=res
            if 'paired' not in res:print(name,'no pairs');continue
            print(name,res['paired']['n'],[round(x[4],3) for x in res['paired']['bounds']],
             [round(x[4],3) for x in res['adjusted'].get('bounds',[])],res['paired']['missing'])
    save(out/'results.json',summary)
    save(out/'done.json',dict(protocol=pr,n=len(rows),keys=KEYS,missing=sum(x['score'] is None for x in rows),source=sha(f/'done.json'),code=sha(Path(__file__)),api=0,hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
