"""Pairwise draft transfer with choices committed before binding existing labels."""
from .choose import values,eligible,features,PACK,NAMES,extract,write
from .extend import BASE,BRIDGE,ARMS,records,verify,sha,read,load,save,digest
from .score import bind,stat,vector,bounds
from ..lesson_rank.pack import ALIGN
from pathlib import Path
import sys
import numpy as np
from collections import Counter

CONDITIONS={'old':('oldjoint314','oldsft314'),'hint':ARMS[:2],'blank':ARMS[2:]}
METHODS=('last','minimum','short','main','random')
def sources():
    return {str(p):sha(p) for p in [Path(__file__),BASE/'transfer01/transfer.json',BASE/'freeze01/done.json',
         BASE/'fit01/done.json',PACK/'public.jsonl',Path(__file__).with_name('choose.py')]}
def freeze(out):
    lock=sources()
    src,files=records()
    d=BASE/'transfer01'
    transfer=load(d/'transfer.json')
    assert transfer['sources']==files and transfer['done']==sha(d/'done.json')
    assert verify(d)['lock']==load(BASE/'encode01/done.json')['lock']
    info,x,r,t=features(d/'dev')
    assert info==src
    assert verify(BASE/'freeze01')['fit']==sha(BASE/'fit01/done.json')
    verify(BASE/'fit01')
    pub=read(PACK/'public.jsonl')
    assert sha(PACK/'public.jsonl')==load(PACK/'manifest.json')['dev']
    old=read(BASE/'freeze01/choices.jsonl')
    raw={a:read(BRIDGE/a/'responses.jsonl') for a in ARMS}
    flat=[raw[ARMS[z['i']]][z['j']]['content'] for z in src]
    models={k:dict(np.load(BASE/'fit01'/name/'model.npz',allow_pickle=False)) for k,name in [('main','real'),('random','random')]}
    preds=values(models,x,r,t,flat)
    idx={z['j']:i for i,z in enumerate(src) if z['i']==0}
    rows=[]
    for j,(p,c) in enumerate(zip(pub,old,strict=True)):
        assert p['id']==c['id'] and (j in idx)==(not c['image'])
        for mode,arms in CONDITIONS.items():
            texts=p['texts'][2:4] if mode=='old' else [raw[a][j]['content'] for a in arms]
            allowed,flags,image=eligible(p['public'],texts)
            assert c['image']==image and c['qid']==extract(p['public'])[0]
            scores={}
            if not image:
                ix=idx[j]+(2 if mode=='blank' else 0)
                scores={k:c['score'][k][2:4] if mode=='old' else preds[k][ix:ix+2].tolist() for k in METHODS}
                assert scores['short']==[-len(s) for s in texts]
            choices={k:int(not image and scores[k][1]>scores[k][0]) for k in METHODS}
            choices.update(joint=0,sft=int(not image),fixed=1,keep=choices['last'] if 1 in allowed else 0)
            rows.append(dict(j=j,id=p['id'],qid=c['qid'],mode=mode,image=image,hashes=list(map(digest,texts)),
                         refs=[f['refs'] for f in flags],choice=choices,scores=scores))
    assert len(rows)==420 and lock==sources()
    write(out/'choices.jsonl',rows)
    save(out/'done.json',dict(sources=lock,hashes={'choices.jsonl':sha(out/'choices.jsonl')}))

def cluster(rows,v):
    q,j=np.unique([r['qid'] for r in rows],return_inverse=True)
    n=len(q)
    weights=np.random.default_rng(42).multinomial(n,[1/n]*n,size=10000)
    z=weights@np.bincount(j,weights=v)/(weights@np.bincount(j))
    return dict(n=len(v),q=n,mean=float(np.mean(v)),ci=np.quantile(z,[.025,.975]).tolist())
def math(rows,k):
    pairs=[r for r in rows if set(r['tags'])=={'P','E'}]
    def credit(row):
        if k in METHODS and row['scores'][k][0]==row['scores'][k][1]:return .5
        return int(row['tags'][row['choice'][k]]=='P')
    hits=[credit(r) for r in pairs]
    def subset(i):
        x=[credit(r) for r in pairs if r['tags'][i]=='P']
        return [sum(x),len(x)]
    return dict(hits=sum(hits),ties=hits.count(.5),**cluster(pairs,hits),joint_P=subset(0),sft_P=subset(1),
           selected=dict(Counter(r['tags'][r['choice'][k]] for r in rows)),switch=sum(r['choice'][k] for r in rows),
           changed_refs=sum(r['refs'][0]!=r['refs'][r['choice'][k]] for r in rows))
def receipts(pub):
    cache,files=bind(pub,load(PACK/'manifest.json'))
    protocol=load(ALIGN/'model_evaluation/config.json')['protocol']
    cache={'oldjoint314':cache[NAMES[2]],'oldsft314':cache[NAMES[3]],'parent':cache[NAMES[0]]}
    for a in ARMS:
        folder=BRIDGE/a
        path=folder/'responses.jsonl'
        assert sha(path)==load(folder/'verified.json')['sha256']==load(folder/'verified_remote.json')['sha256']
        assert [z['id'] for z in read(path)]==protocol['ids']
        if a not in ARMS[:2]:continue
        e=folder/'evaluation'
        for f in ['scores.jsonl','config.json','calls.jsonl']:files[str(e/f)]=sha(e/f)
        c=load(e/'config.json')
        assert all(c[k]==v for k,v in protocol.items()) and c['sha256'][a]==sha(path)
        scores=[r for r in read(e/'scores.jsonl') if r['arm']==a]
        calls=read(e/'calls.jsonl')
        assert len(calls)==140 and {v['id'] for v in calls}==set(protocol['ids'])
        assert all(v['arm']==a and v.get('model',c['judge'])==c['judge'] for v in calls)
        cache[a]={v['id']:v['content_scores'] for v in scores}
        assert len(cache[a])==len(scores) and set(cache[a])<=set(protocol['ids'])
        for v in cache[a].values():vector(v)
    return cache,files

def content(rows,k):
    def present(z,m):return z['scores'][z['source'][m]] is not None
    def comparison(coef):
        valid=[r for r in rows if all(present(r,m) for m in coef)]
        # Half a score can be 1/8 of a point. Use a cluster interval without
        # the 1/4-point exact test for the coin-flip policy.
        def summary(pop):
            x=np.array([bounds(r,coef) for r in pop])[:,:,4]
            return dict(n=len(pop),bounds=x.mean(0).tolist(),ci=[cluster(pop,x[:,i])['ci'][i] for i in (0,1)])
        return dict(full=summary(rows),both=summary(valid))
    res={m:comparison({k:1,m:-1}) for m in ('joint','sft','parent') if m!=k}
    if k not in ('joint','sft'):res['coin']=comparison({k:1,'joint':-.5,'sft':-.5})
    return dict(n=sum(present(r,k) for r in rows),bounds=[v[4] for v in stat(rows,{k:1})['bounds']],vs=res)

def evaluate(out):
    d=BASE/'transfer_freeze01'
    assert verify(d)['sources']==sources()
    rows=read(d/'choices.jsonl')
    pub=read(PACK/'public.jsonl')
    cache,files=receipts(pub)
    f=BRIDGE/'final_math01/labels.json'
    files[str(f)]=sha(f)
    labels={r['i']:r for r in load(f)}
    by={k:[] for k in CONDITIONS}
    for z in rows:
        j=z['j'];mode=z['mode'];arms=CONDITIONS[mode]
        assert (j in labels)!=z['image'] and pub[j]['id']==z['id']
        if not z['image']:
            m=labels[j]
            assert m['q']==z['qid'] and z['hashes']==[m['arms'][a]['hash'] for a in arms]
            z['tags']=[m['arms'][a]['label'] for a in arms]
        if mode!='blank':
            by[mode].append(dict(id=z['id'],qid=z['qid'],source={k:arms[v] for k,v in z['choice'].items()}|{'parent':'parent'},
                          scores={a:cache[a].get(z['id']) for a in (*arms,'parent')}))
    scores={}
    for key in (*CONDITIONS,'transfer'):
        part=[r for r in rows if not r['image'] and (r['mode']==key or key=='transfer' and r['mode']!='old')]
        scores[key]={k:math(part,k) for k in (*METHODS,'keep','joint','sft')}
    assert scores['old']['last']['hits']==18 and scores['old']['last']['n']==23
    rated={m:{k:content(pop,k) for k in pop[0]['source'] if k!='parent'} for m,pop in by.items() if pop}
    write(out/'review.jsonl',rows)
    for k,pop in by.items():
        if pop:write(out/(k+'.jsonl'),pop)
    save(out/'results.json',dict(math=scores,content=rated))
    save(out/'done.json',dict(receipts=files,api=0,code=sha(Path(__file__)),input=sha(d/'done.json'),
                          hashes={f.name:sha(f) for f in out.iterdir()}))
    print(scores['transfer']['last'])
if __name__=='__main__':
    assert __debug__
    out=BASE/sys.argv[2]
    out.mkdir()
    {'freeze':freeze,'evaluate':evaluate}[sys.argv[1]](out)
