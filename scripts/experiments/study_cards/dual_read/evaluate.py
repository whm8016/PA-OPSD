"""Offline estimation from authenticated Content receipts, with correlated failures."""
from .freeze import *
from itertools import combinations
from collections import Counter
import numpy as np
from ..lesson_rank.evaluate import bind
from ..harness.cross_scores import vector,stat
from ..step_guard.transfer import receipts

def interval(rows,values):
    y=np.asarray(values,dtype=float)
    if not len(y):return None
    if y.ndim==1:y=np.stack([y,y],axis=1)
    assert y.shape==(len(rows),2) and np.all(np.isfinite(y)) and np.all(y[:,1]>=y[:,0]-1e-9)
    q,j=np.unique([x['qid'] for x in rows],return_inverse=True)
    n=len(q)
    w=np.random.default_rng(42).multinomial(n,[1/n]*n,size=10000)
    sums=np.zeros((n,2));np.add.at(sums,j,y)
    sims=w@sums/(w@np.bincount(j))[:,None]
    return dict(n=len(rows),q=n,bounds=y.mean(0).tolist(),ci=[np.quantile(sims[:,i],p).item() for i,p in enumerate((.025,.975))])
def ranges(r,coef):
    assert abs(sum(coef))<1e-7
    lo=hi=0.
    for k,v in enumerate(coef):
        if not v:continue
        s=r['scores'][NAMES[k]]
        if s is None:
            lo+=min(v,v*5);hi+=max(v,v*5)
        else:
            t=vector(s)[4]*v
            lo+=t;hi+=t
    return [lo,hi]
def action(r,origin,k):
    a=r['multi'][origin]
    if k=='parent':return [origin]
    if k=='coin':return a['pool']
    return [a['choices'][k]]
def coef(r,k,other,origins):
    w=np.zeros(6)
    for i in origins:
        for key,sign in [(k,1),(other,-1)]:
            pool=action(r,i,key)
            w[pool]+=sign/len(pool)/len(origins)
    w[np.abs(w)<1e-12]=0
    return w
def alternative(rows,k,b,origins):
    vals=[ranges(r,coef(r,k,b,origins)) for r in rows]
    return interval(rows,vals)
def primary(rows,k):
    def val(r):return r['scores'][r['source'][k]]
    valid=[r for r in rows if val(r) is not None]
    both=[r for r in valid if r['scores'][NAMES[0]] is not None]
    change=[r for r in rows if r['source'][k]!=NAMES[0]]
    ans=dict(n=len(valid),chosen=dict(Counter(r['source'][k] for r in rows)),changed=len(change),score=stat(rows,{k:1}))
    if k!='parent':
        cf={'parent':-1,k:1}
        ans.update(full=stat(rows,cf),both=stat(both,cf),switch=stat(change,cf),
                  switch_valid=stat([r for r in both if r['source'][k]!=NAMES[0]],cf))
    return ans

def paircheck(rows):
    # Pair support is set without looking at scores. Average contributions before
    # resampling: each student retains total mass one for all 15 possible pairs.
    x=[r for r in rows if not r['image']]
    ans={}
    for keep in [False,True]:
        for event in ['all','same','split','tie']:
            values={k:[] for k in ['math','ped','both']}
            count=0;covered=0;sub=[]
            for r in x:
                weights={k:np.zeros(6) for k in values}
                den=0
                for i,j in combinations(range(6),2):
                    if keep and r['flags'][i]['refs']!=r['flags'][j]['refs']:continue
                    z=pairvote([r['math'][i],r['math'][j]],[r['ped'][i],r['ped'][j]])
                    if event!='all' and z['vote']!=event:continue
                    den+=1
                    for k,w in weights.items():
                        sign=z[k] if k!='both' else z['math'] if z['vote']=='same' else 0
                        w[j]+=.5*sign;w[i]-=.5*sign
                if not den:continue
                sub.append(r)
                count+=den;covered+=1
                for k,w in weights.items():values[k].append(ranges(r,w/den))
            ans[('fixed_' if keep else 'any_')+event]=dict(pairs=count,students=covered,
                                            **{k:interval(sub,v) for k,v in values.items()})
    return ans
def math_eval(zs,labels):
    out={}
    tagged=[]
    for r in zs:
        if r['image']:continue
        z=labels[r['j']]
        assert z['q']==r['qid']
        for mode,(left,right) in PAIRS.items():
            names={'old':('oldjoint314','oldsft314'),'hint':ARMS[:2],'blank':ARMS[2:]}[mode]
            grades=[z['arms'][n] for n in names]
            assert [v['hash'] for v in grades]==[r['h'][i] for i in [left,right]]
            tags=[v['label'] for v in grades]
            t=dict(qid=r['qid'],mode=mode,j=r['j'],tags=tags,**r['pairs'][mode])
            t['p_e']=set(tags)=={'E','P'}
            tagged.append(t)
    for mode in [*PAIRS,'new','total']:
        group=[z for z in tagged if mode==z['mode'] or mode=='total' or mode=='new' and z['mode']!='old']
        ep=[r for r in group if r['p_e']]
        rep={}
        for key in ['all','same','split','tie']:
            sub=[r for r in ep if key=='all' or r['vote']==key]
            rep[key]={}
            for k in ['math','ped','dual']:
                y=[.5 if not r[k] and k!='dual' else int(r['tags'][int(r[k]>0)]=='P') for r in sub]
                rep[key][k]=dict(hits=sum(y),n=len(y),interval=interval(sub,y))
        rep['selected']={k:dict(Counter(r['tags'][int(r[k]>0)] for r in group)) for k in ['math','ped','dual']}
        out[mode]=rep
    return out,tagged

def validate(d):
    assert verify(d)['files']==lock()
    rows=read(d/'choices.jsonl')
    copy=read(PRIOR/'freeze01/choices.jsonl')
    verify(PRIOR/'freeze01')
    assert len(rows)==140
    for r,(data,texts),old in zip(rows,inputs(),copy,strict=True):
        assert all(r[k]==v for k,v in data.items())
        assert r['multi'][0]['allowed']==old['eligible']
        assert r['multi'][0]['choices']['math']==old['choice']['last']
        if not r['image']:assert r['math'][:6]==old['score']['last']
    return rows

def run(out):
    out.mkdir()
    frozen=BASE/'freeze01'
    rows=validate(frozen)
    pub=read(PACK/'public.jsonl')
    cache,rec=bind(pub,load(PACK/'manifest.json'))
    assert sum(map(len,cache.values()))==829
    scored=[]
    for z in rows:
        a=z['multi'][0]['choices']
        assert z['flags'][a['dual']]['refs']==z['flags'][0]['refs']
        scored.append(dict(id=z['id'],qid=z['qid'],scores={n:cache[n].get(z['id']) for n in NAMES},
                           source={'parent':NAMES[0],**{k:NAMES[i] for k,i in a.items()}},
                           multi=z['multi'],flags=z['flags'],image=z['image'],math=z.get('math'),ped=z.get('ped')))
    write(out/'paired.jsonl',scored)
    switches=[z for z in scored if z['source']['dual']!=NAMES[0]]
    overall={k:primary(scored,k) for k in ['parent',*ORDER]}
    result=dict(primary=overall,changes=dict(Counter(len(z['multi'][0]['pool']) for z in switches)),
                versus={k:alternative(scored,'dual',k,[0]) for k in [*ORDER[1:],'coin']},
                changed_vs={k:alternative(switches,'dual',k,[0]) for k in ('on_math','on_ped','coin')},
                origins={k:[alternative(scored,k,'parent',[i]) for i in range(6)] for k in ('math','ped','dual','ungated')},
                average={k:alternative(scored,k,'parent',range(6)) for k in (*ORDER,'coin')},
                pairs=paircheck(scored))
    for k in ('math','ped','dual','ungated'):
        assert np.allclose(result['origins'][k][0]['bounds'],np.array(overall[k]['full']['bounds'])[:,4])
    upper=[]
    for z in scored:
        s=[vector(z['scores'][NAMES[i]]) for i in z['multi'][0]['allowed']]
        upper.append([max(v[4] if v is not None else b for v in s) for b in (1,5)])
    result['oracle']=interval(scored,upper)
    lab=BRIDGE/'final_math01/labels.json'
    result['math'],cases=math_eval(rows,{t['i']:t for t in load(lab)})
    write(out/'math.jsonl',cases)
    assert result['math']['new']['all']['math']['hits']==37
    aux,files=receipts(pub)
    for mode in ('old','hint'):
        data=[]
        for z in rows:
            names=['oldjoint314','oldsft314'] if mode=='old' else list(ARMS[:2])
            use=z['pairs'].get(mode,dict(dual=0,ped=0,math=0))
            data.append(dict(id=z['id'],qid=z['qid'],source={'base':names[0],**{k:names[int(use[k]>0)] for k in ('dual','math','ped')}},
                             scores={n:aux[n].get(z['id']) for n in names}))
        result[mode]={k:stat(data,{k:1,'base':-1}) for k in ('math','ped','dual')}
        write(out/(mode+'.jsonl'),data)
    save(out/'results.json',result)
    save(out/'done.json',dict(frozen=sha(frozen/'done.json'),lab=sha(lab),receipts=rec,
                            extra=files,api=0,code=sha(Path(__file__)),hashes={p.name:sha(p) for p in out.iterdir()}))
    print(result['origins']['dual'][0],result['average']['dual'])
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
