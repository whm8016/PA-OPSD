"""Content single-function contrasts. No choice or dropped row can depend on judge values."""
from .common import *
import numpy as np
from .judging_gate import inspect
SEED=1218
BOOT=50000
ALPHA=.05/3
CONTRAST=['original','total','other','ask','hint']
def vector(scores):
    if scores is None:return None
    assert set(scores)==set(FIELDS[:5])
    a=[scores[f] for f in FIELDS[:5]]
    assert all(type(v) is int and 1<=v<=5 for v in a)
    return np.array(a+[sum(a[:4])/4.],dtype=np.float64)
def per_row(t,k):
    return vector(t['values'][assign(t,k)])
def slot(t,k):
    return t['slots'][assign(t,k)]
def interval(t,k):
    y=per_row(t,k)
    return np.full((2,len(FIELDS)),1.,dtype=float)*np.array([[1.],[5.]]) if y is None else np.stack([y,y])
def effect(t,a,b):
    if slot(t,a)==slot(t,b):
        assert np.array_equal(interval(t,a),interval(t,b))
        return np.zeros((2,len(FIELDS)))
    return interval(t,a)-interval(t,b)[::-1]
def boot_rows(g,trials=BOOT,seed=SEED):
    ids=sorted({r['cluster'] for r in g});n=len(ids)
    count=np.array([sum(r['cluster']==k for r in g) for k in ids],dtype=np.float64)
    which=[ids.index(t['cluster']) for t in g]
    # Each sampled cluster contributes all of its students, retaining person weighting.
    w=np.random.default_rng(seed).multinomial(n,[1./n]*n,size=trials).astype('float64')
    denom=(w@count)[:,None]
    return w[:,which]/denom
def summarize(d,weights,alpha=ALPHA):
    assert d.shape[1:]==(2,len(FIELDS)) and np.all(d[:,0]<=d[:,1]+1.e-12)
    obs=d.mean(0)
    norm=weights@d.reshape(len(d),-1)
    b=norm.reshape(len(weights),2,-1)
    cil=np.quantile(b[:,0],alpha/2,axis=0)
    cih=np.quantile(b[:,1],1-alpha/2,axis=0)
    out={}
    for j,key in enumerate(FIELDS):
        x=d[:,0,j];y=d[:,1,j]
        same=np.isclose(x,y,atol=1e-12)
        out[key]=dict(lower=float(obs[0,j]),upper=float(obs[1,j]),mean=float(obs[0,j]) if same.all() else None,
            ci=[float(cil[j]),float(cih[j])],positive=int((x>1.e-12).sum()),negative=int((y< -1.e-12).sum()),
            tied=int((same&(abs(x)<1.e-12)).sum()),missing=int((~same).sum()))
    return out
def contrasts(group,weights,a,b):
    paired=np.stack([effect(t,a,b) for t in group])
    stats=summarize(paired,weights)
    changed=sum(assign(t,a)!=assign(t,b) for t in group)
    return dict(n=len(group),nq=len(set(t['q'] for t in group)),nc=len(set(t['cluster'] for t in group)),
       distinct_action=changed,distinct_slot=sum(slot(t,a)!=slot(t,b) for t in group),stats=stats)
def report_group(g,weights):
    means={};diffs={}
    for a in ALL:
        values=[per_row(t,a) for t in g]
        known=[x for x in values if x is not None]
        stats=summarize(np.stack([interval(t,a) for t in g]),weights)
        for j,f in enumerate(FIELDS):
            official=float(np.mean([v[j] for v in known])) if known else None
            stats[f]['observed']=official
            stats[f]['rounded_one']=round(official,1) if official is not None else None
        means[a]=dict(valid=len(known),missing=len(values)-len(known),stats=stats,
                   asks=sum(assign(t,a)=='ask' for t in g),hints=sum(assign(t,a)=='hint' for t in g))
    for k in CONTRAST:diffs['own-'+k]=contrasts(g,weights,'own',k)
    for a,b in [('ask','hint'),('ask','original'),('hint','original'),('total','original'),('other','original')]:
        diffs[a+'-'+b]=contrasts(g,weights,a,b)
    return dict(n=len(g),clusters=len({x['cluster'] for x in g}),arms=means,deltas=diffs)
def shuffled(g):
    byq=defaultdict(list)
    for t in g:byq[t['q']].append(t)
    gs=[];terms=[];raw=[]
    for q,m in byq.items():
        prop=sum(assign(t,'own')=='ask' for t in m)/len(m)
        if prop==1 or prop==0:continue
        vec=[]
        for t in m:
            other='hint' if assign(t,'own')=='ask' else 'ask'
            coeff=1-prop if other=='hint' else prop
            d=coeff*effect(t,'own',other)
            terms.append(d);gs.append(t);vec.append(d)
        raw.append(dict(q=q,n=len(m),ask_fraction=prop,overall=np.mean(vec,axis=0)[:,4].tolist(),four=np.mean(vec,axis=0)[:,5].tolist()))
    assert len(gs)==54 and len(raw)==15
    return dict(n=len(gs),clusters=len({t['cluster'] for t in gs}),q=raw,stats=summarize(np.stack(terms),boot_rows(gs)))
def run(out,gate,review,scoring):
    assert load(pin(scoring))['checked'] and load(pin(scoring))['approved']==gate
    cfg=load(pin(gate));folder=cfg['source']
    jobs,links,c=inspect(folder)
    assert cfg['review']==review
    audit=rows(pin(review,'samples.jsonl'))
    scores={z['slot']:z['scores'] for z in rows(pin(scoring,'samples.jsonl'))}
    assert len(scores)==len(jobs)
    data=[]
    for x,l,a in zip(frozen(),links,audit,strict=True):
        assert x['id']==l['id'] and x['u']==a['u'] and x['choice']==a['choice']
        vals={arm:scores[j] for arm,j in l['arms'].items()}
        row={k:x[k] for k in ['u','q','cluster','choice','strict','image','score','prediction']}
        row.update(slots=l['arms'],values=vals,pair=a['pair'],support=x['current']['weight'],donor=x['donor'])
        data.append(row)
    dump(out/'samples.jsonl',data)
    subset=groups(data)
    subset.update(AH=[t for t in data if t['pair']=='AH'],
        other_action=[t for t in data if t['pair']!='AH'],image=[t for t in data if t['image']],
        text=[t for t in data if not t['image']],support=[t for t in data if t['support']>0],
        no_support=[t for t in data if not t['support']])
    for k,g in subset.items():
        if not g:continue
        w=boot_rows(g)
        z=report_group(g,w)
        write(out/(k+'.json'),z)
        print(k,len(g),{x:round(z['deltas']['own-'+x]['stats']['overall_score']['lower'],4) for x in CONTRAST})
    write(out/'within_question.json',shuffled(data))
    write(out/'verified.json',dict(inputs=[gate,review,scoring],n=140,bootstrap=BOOT,seed=SEED,alpha=ALPHA,
         main='overall_score',supplementary=FIELDS[:4]+['four_mean'],choices=sha(C/'dev_policy.jsonl'),
         plan=sha(PLAN),api=0))
