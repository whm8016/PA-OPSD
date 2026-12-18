"""Fixed panel, question-cluster bootstrap and two primary hypothesis tests."""
from .official import DIMS,original
from .prepare import *
from .assess import blind,labels,stats
from .score import p_exact
from ..tutor_claim.audit import verify_output
import math
import numpy as np
def paired(ds):
    totals=Counter()
    for qid,v in ds:totals[qid]+=v
    if not ds:return None
    size=Counter(k for k,v in ds)
    keys=sorted(totals);n=len(keys)
    values=np.array([totals[k] for k in keys]);count=np.array([size[k] for k in keys])
    rng=np.random.default_rng(121717);ix=rng.integers(0,n,size=(20000,n))
    means=values[ix].sum(1)/count[ix].sum(1)
    f=sum(v>0 for k,v in ds);g=sum(v<0 for k,v in ds)
    units=[int(round(4*v)) for v in values]
    assert np.allclose(values*4,units)
    return dict(n=len(ds),questions=n,gain=float(sum(totals.values())/len(ds)),win=int(f),lose=int(g),tie=int(len(ds)-f-g),
        ci=[float(v) for v in np.quantile(means,[.025,.975])],p=p_exact(units))
def holm(d):
    a,b=sorted(d,key=d.get)
    return {a:min(1,2*d[a]),b:min(1,max(d[b],2*d[a]))}
def load_scores(b,dirs):
    by={};cost=[];found={}
    for name in dirs:
        d=b/name;z=read(d/'config.json');src=b/z['source'];done=read(d/'done.json')
        assert done['sha']==digest(d/'scores.jsonl') and z['links']==digest(src/'links.jsonl') and z['bank']==digest(src/'bank.jsonl')
        assert all(digest(k)==v for k,v in z['inputs'].items())
        xs=rows(d/'scores.jsonl')
        assert len(xs)==len(set(v['key'] for v in xs))==z['unique']
        ys={x['key']:x for x in xs}
        for x in rows(src/'links.jsonl'):
            v=ys[x['key']];assert v['id']==x['id']
            score=v.get('content_scores')
            if score:
                score={**score,'avg':sum(score[k] for k in DIMS)/4}
                assert all(1<=t<=5 for t in score.values())
                assert found.setdefault(x['key'],score)==score
            assert (x['i'],x['name']) not in by
            by[x['i'],x['name']]=dict(x,score=score)
        cost.append(done)
    return by,cost
def content(o,*dirs):
    b=o.parent;by,cost=load_scores(b,dirs);o.mkdir()
    people=rows(PRE/'panel01/dev.jsonl')
    groups=['parent','once','fixed','live','perm']
    assert len(by)==700
    table={};delta={}
    for t in people:
        for k in groups:
            x=by[t['i'],k];assert x['q']==facts(t)[0] and x['id']==t['id']
            add(o/'items.jsonl',x)
    for a in groups:
        xs=[by[t['i'],a] for t in people];vs=[x['score'] for x in xs if x['score']]
        sums={k:sum(v[k] for v in vs) for k in [*DIMS,'avg','overall_score']}
        table[a]=dict(n=len(vs),tokens=sum(x['n'] for x in xs)/140,missing=[x['i'] for x in xs if not x['score']],
            means={k:s/len(vs) for k,s in sums.items()} if vs else {},
            bounds={k:[(s+u*(140-len(vs)))/140 for u in (1,5)] for k,s in sums.items()})
    for a in ['parent','fixed','once','perm']:
        deltas={}
        for k in ['avg',*DIMS,'overall_score']:
            vs=[];lo=hi=0;same=0
            for t in people:
                x,y=[by[t['i'],g] for g in ['live',a]]
                same+=x['key']==y['key']
                u,v=x['score'],y['score']
                if u and v:vs.append((x['q'],u[k]-v[k]))
                if x['key']!=y['key']:
                    lo+=(u[k] if u else 1)-(v[k] if v else 5)
                    hi+=(u[k] if u else 5)-(v[k] if v else 1)
            deltas[k]=dict(comparison=paired(vs),same=same,bounds=[lo/140,hi/140])
        delta[a]=deltas
    tests=holm({k:delta[k]['avg']['comparison']['p'] for k in ['fixed','once']})
    report=dict(table=table,live_minus=delta,holm=tests,cost=cost,sha=digest(o/'items.jsonl'))
    write(o/'summary.json',report)
    for a,v in table.items():print(a,v['n'],v['means'])
    for k,v in delta.items():print(k,v['avg'])
    print(tests)
def subset(o,stage):
    b=o.parent
    assert read(b/('audit_'+stage)/'ok.json')['passed']
    ds=rows(PRE/'panel01/dev.jsonl')
    keep=[j for j,t in enumerate(ds) if not any('image_' in x for x in elements(t)) and any(facts(t)[1:])]
    assert len(keep)==61
    files={'parent':original(b)}
    files.update({a:b/stage/'result'/(a+'_dev.jsonl') for a in ['live','fixed','perm','once']})
    data={};tok=Tokenizer.from_file(str(TOK))
    for k,f in files.items():
        xs=rows(f)
        for t,x in zip(ds,xs,strict=True):verify_output(t,x,tok,192)
        data[k]=[xs[j] for j in keep]
    o.mkdir();blind(o,[ds[j] for j in keep],data)
def evidence(o,src,dk):
    b=o.parent;by=labels(o,src,dk);r=stats(by)
    ts=rows(b/src/'people.jsonl');delta={}
    for k in ['parent','fixed','once','perm']:
        metrics={}
        for name in ['ok','use','math','assume','history','direct']:
            ds=[];additions=[];loss=[]
            for t in ts:
                x,y=[by[t['i'],g] for g in ['live',k]]
                d=int(x[name])-int(y[name])
                ds.append((facts(t)[0],d))
                if d==1:additions.append(t['i'])
                if d==-1:loss.append(t['i'])
            metrics[name]=dict(comparison=paired(ds),add=additions,remove=loss)
        delta[k]=metrics
    write(o/'summary.json',dict(table=r,delta=delta,sha=digest(o/'items.jsonl')))
    print(r)
if __name__=='__main__':globals()[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
