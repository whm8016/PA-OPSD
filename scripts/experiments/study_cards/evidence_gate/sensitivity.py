"""Paired robustness and small diagnostic panels. No network or model calls."""
from .panel import BASE,verify,read,load,sha,Path,write,save,sys,split
from .blind import key
from ..harness.cross_scores import bounds,vector
from collections import Counter
import numpy as np

def effect(data,co):
    v=np.array([bounds(t,co) for t in data])[:,:,4]
    ids,index=np.unique([x['qid'] for x in data],return_inverse=True)
    k=len(ids)
    assert k>1
    sums=np.zeros((k,2))
    np.add.at(sums,index,v)
    sizes=np.bincount(index)
    deleted=(sums.sum(axis=0)-sums)/(len(data)-sizes)[:,None]
    draws=np.random.default_rng(1216).multinomial(k,[1/k]*k,size=20000)
    sims=(draws@sums)/(draws@sizes)[:,None]
    complete=[i for i,x in enumerate(data) if all(x['scores'][a] is not None for a in co)]
    certain=v[complete,0]
    return dict(n=len(v),q=k,bounds=v.mean(0).tolist(),equal=(sums/sizes[:,None]).mean(0).tolist(),
        ci=[float(np.quantile(sims[:,i],p)) for i,p in enumerate([.025,.975])],
        leave_one=[float(deleted[:,0].min()),float(deleted[:,1].max())],
        win=int((certain>0).sum()),tie=int((certain==0).sum()),loss=int((certain<0).sum()),
        missing=len(data)-len(complete))

def review(data,raw,labels):
    table={}
    for z in labels:
        i=z['number'];a=z['arm'];r=data[i-1]
        assert key(raw[i-1][a]['text'])==z['digest']
        y=vector(r['scores'][a])
        value=np.array([[1.,1.],[5.,5.]]) if y is None else np.tile(y[4:],(2,1))
        t=table.setdefault(i,{})
        if z['label'] in t:
            assert np.array_equal(t[z['label']][1],value)
        t[z['label']]=(z['code'],value)
    result=[]
    assert len(table)==20
    for i,t in table.items():
        if not {'P','E'}<={c for c,v in t.values()}:continue
        p,e=[np.mean([v for c,v in t.values() if c==s],axis=0) for s in ['P','E']]
        result.append(dict(number=i,q=data[i-1]['qid'],P=p.tolist(),E=e.tolist(),diff=(p-e[::-1]).tolist()))
    d={}
    if result:
        x=np.array([z['diff'] for z in result])
        for j,k in enumerate(['mean','overall']):
            v=x[:,:,j]
            d[k]=dict(bounds=v.mean(0).tolist(),win=int((v[:,0]>0).sum()),tie=int((v==0).all(1).sum()),
                loss=int((v[:,1]<0).sum()),uncertain=int(((v[:,0]!=v[:,1])&(v[:,0]<=0)&(v[:,1]>=0)).sum()))
    return dict(n=len(result),scores=d,items=result)

def run(out,folder):
    src=BASE/folder
    stat=load(src/'summary.json')
    assert load(src/'recheck.json')['replay_requests']==0 and stat['attempts']==273
    data=read(src/'paired.jsonl')
    f=BASE/'audit_full01'
    assert sha(f/'paired.jsonl')==load(f/'verified.json')['hashes']['paired.jsonl']
    raw=read(f/'paired.jsonl')
    subsets={'all':data,'recall':[],'other':[],'image':[],'text':[]}
    for i,(r,x,d) in enumerate(zip(data,raw,read(BASE/'full_panel01/dev.jsonl'),strict=True),1):
        assert r['i']==i==x['number'] and r['id']==x['id']==d['id'] and x['q']==r['qid']==d['q']
        assert x['prediction']==d['prediction']
        subsets['recall' if x['prediction']=='Recall Failure' else 'other'].append(r)
        subsets['image' if 'image_' in split(d)[0] else 'text'].append(r)
    assert [len(v) for v in subsets.values()]==[140,32,108,54,86]
    results={}
    for pair,info in stat['pairs'].items():
        a,b=pair.split('-')
        t=results[pair]={k:effect(g,{a:1,b:-1}) for k,g in subsets.items()}
        for k,j in [('ci','ci'),('bounds','bounds'),('equal','equal_q')]:
            assert np.allclose(t['all'][k],np.array(info['full'][j])[:,4])
        print(pair,t['all'])
    assert verify(BASE/'math_labels01')['api']==0
    small=review(data,raw,read(BASE/'math_labels01/rows.jsonl'))
    print(small['n'],small['scores'])
    out.mkdir()
    save(out/'effects.json',results);save(out/'cases.json',small)
    save(out/'done.json',dict(api=0,source={p:sha(src/p) for p in ['summary.json','recheck.json','paired.jsonl']},
        labels=sha(BASE/'math_labels01/done.json'),plan=sha(BASE/'配对分析.md'),code=sha(Path(__file__)),
        hashes={p.name:sha(p) for p in out.iterdir()}))

if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
