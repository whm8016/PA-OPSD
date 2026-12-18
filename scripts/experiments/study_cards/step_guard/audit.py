"""Independently reconstruct readouts, visibility, paired arithmetic and bootstrap samples."""
import numpy as np
from pathlib import Path
import re,json,sys,hashlib
from .learn import BASE,REV,PACK,load,sha,read,save,verify

def representation(src):
    rows=read(src/'rows.jsonl')
    x=np.load(src/'vectors.npy').astype('d')
    ends=np.cumsum([len(z['logits']) for z in rows])
    assert len(x)==ends[-1]
    X=[];r=[];t=[]
    for a,b,z in zip([0,*ends[:-1]],ends,rows,strict=True):
        h=x[a:b]
        w=np.exp(-np.array(z['logits']))
        X.append(np.average(h/(h*h).sum(1,keepdims=True)**.5,axis=0,weights=w))
        r.append(min(z['logits']));t.append(z['logits'][-1])
    return np.array(X),np.array(r),np.array(t)

def run(out):
    out.mkdir()
    score=BASE/'score01'
    assert verify(score)['code']==sha(Path(__file__).with_name('score.py'))
    p=load(score/'proof.json')
    for k,h in p['locks'].items():
        assert sha(BASE/k/'done.json')==h
        verify(BASE/k)
    for path,h in p['receipts']['files'].items():assert sha(Path(path))==h
    enc=BASE/'encode01'
    raw=read(enc/'input.jsonl')
    assert raw==sum([read(enc/k/'input.jsonl') for k in ('train','edit','dev')],[])
    assert read(enc/'rows.jsonl')==sum([read(enc/k/'rows.jsonl') for k in ('train','edit','dev')],[])
    assert np.array_equal(np.load(enc/'vectors.npy'),np.concatenate([np.load(enc/k/'vectors.npy') for k in ('train','edit','dev')]))
    assert len(raw)==1083
    x,r,t=representation(enc/'dev')
    u,v,_=representation(enc/'train')
    model=dict(np.load(BASE/'fit01/real/model.npz'))
    assert model['alpha']==1
    w=model['mix']
    # Independently recompute optimum residual on both paired contrasts.
    d=np.vstack([u[1::3]-u[::3],u[1::3]-u[2::3]])
    margin=d@w
    residual=.0001*w-(d/(1+np.exp(margin))[:,None]).mean(axis=0)
    assert np.linalg.norm(residual)<1e-6
    pred=(x@w)/np.sqrt((margin**2).mean())
    pub=read(PACK/'public.jsonl')
    choices=read(BASE/'freeze01/choices.jsonl')
    paired=read(score/'paired.jsonl')
    results=load(score/'results.json')
    keys=results['keys'][:4]
    check=[];outcomes={};common={}
    names=load(PACK/'manifest.json')['names']
    for j,(z,a,b) in enumerate(zip(pub,choices,paired,strict=True)):
        assert z['id']==a['id']==b['id']
        i=slice(6*j,6*j+6)
        assert np.allclose(a['score']['main'],pred[i],rtol=1e-10,atol=1e-10)
        assert np.array_equal(a['score']['last'],t[i]) and np.array_equal(a['score']['minimum'],r[i])
        raw=z['public'][1]['content'].split('\n知识点:')[0]
        q=raw.splitlines()[1][1:-1]
        refs=[[u for u in re.findall(r'\[([0-9]+)\]',s) if u!=q] for s in z['texts']]
        allowed=[k for k,s in enumerate(z['texts']) if not k or (s.strip() and refs[k]==refs[0] and 'image_' not in raw)]
        assert q==b['qid'] and allowed==a['eligible'] and a['choice']['main'] in allowed
        ix=a['choice']['main']
        assert np.isclose(pred[i][ix],max(pred[i][allowed]),atol=1e-9)
        assert b['source']['main']==names[ix] and z['texts'][ix]==a['selected']
        check.append(dict(j=j,q=q,selection=ix,opportunities=len(allowed)))
    for method in results['arms']:
        if method=='parent':continue
        delta=[]
        for b in paired:
            s=b['source']
            def scalar(arm):
                z=b['scores'][s[arm]]
                return None if z is None else sum(z[k] for k in keys)/4
            a,o=scalar(method),scalar('parent')
            if s[method]==s['parent']:delta.append([0,0]);continue
            delta.append([(a if a is not None else 1)-(o if o is not None else 5),
                          (a if a is not None else 5)-(o if o is not None else 1)])
        calc=np.mean(delta,axis=0)
        want=results['diff'][method]['full']
        assert np.allclose(calc,np.asarray(want['bounds'])[:,4],atol=1e-12)
        outcomes[method]=calc.tolist()
        if method=='main':
            q,j=np.unique([t['q'] for t in check],return_inverse=True)
            assert len(q)==92
            counts=np.random.default_rng(42).multinomial(len(q),[1/len(q)]*len(q),10000)[:,j]
            boot=counts@np.array(delta)/counts.sum(1,keepdims=True)
            ci=[float(np.quantile(boot[:,k],p)) for k,p in enumerate((.025,.975))]
            assert np.allclose(ci,np.array(want['ci'])[:,4],atol=1e-12)
            common.update(ci=ci,matched=sum(t['selection']==0 for t in check))
    save(out/'report.json',dict(code=sha(Path(__file__)),source=sha(score/'done.json'),paired=outcomes,main=common,
                                residual=float(np.linalg.norm(residual)),students=len(check),api=0))
    print(common,outcomes['main'])
if __name__=='__main__':run(BASE/sys.argv[1])
