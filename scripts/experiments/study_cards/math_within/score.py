"""Pair by student and exact cited-ID list, never pooling across students."""
from .pack import *
from ..citation_value.score import bounds,KEYS
from ..time_binding.freeze_eval import archive
import numpy as np
from math import comb

def pairs(rows,short=False):
    groups=defaultdict(list)
    for r in rows:groups[r['q']].append(r)
    out=[]
    for q,z in groups.items():
        assert len({(x['id'],tuple(x['refs'])) for x in z})==1
        p=[x for x in z if x['code']=='P']
        e=[x for x in z if x['code']=='E']
        if not p or not e:continue
        if short:
            gap,u,v=min((abs(a['n']-b['n']),i,j) for i,a in enumerate(p) for j,b in enumerate(e))
            if gap>24:continue
            p,e=[p[u]],[e[v]]
        w=[1/len(p)]*len(p)+[-1/len(e)]*len(e)
        delta=bounds(p+e,w)
        out.append(dict(q=q,number=z[0]['number'],P=[x['label'] for x in p],E=[x['label'] for x in e],
             missing=sum(x['score'] is None for x in p+e),diff=delta.tolist()))
    return out

def summarize(obs):
    n=len(obs)
    if not n:return dict(n=0)
    x=np.array([t['diff'] for t in obs])
    sims=x[np.random.default_rng(1217).integers(n,size=(20000,n))].mean(1)
    d=x[:,:,4]
    wins=int((d[:,0]>0).sum());loss=int((d[:,1]<0).sum());tie=int((d==0).all(1).sum())
    unknown=n-wins-loss-tie
    g=wins+loss
    sign=None if unknown else min(1,2*sum(comb(g,i) for i in range(min(wins,loss)+1))/2**g)
    return dict(n=n,missing=sum(t['missing'] for t in obs),win=wins,tie=tie,loss=loss,unknown=unknown,sign=sign,
            avg=x.mean(0).tolist(),ci=[np.quantile(sims[:,i],p,axis=0).tolist() for i,p in enumerate([.025,.975])])

def run(out):
    out.mkdir()
    p=BASE/'pack01';f=BASE/'labels01'
    assert verify(f)['source']==sha(p/'done.json')
    assert sha(f/'frozen.jsonl')=='55c8589aca9739c43e597ab8786686885ec6f9b17b475d5a4b0e750b6db6bd9d'
    assert verify(p)['plan']==sha(BASE/'预案.md')
    s=CV/'score01'
    info=verify(s)
    assert info['source']==sha(CV/'freeze01/done.json') and verify(CV/'freeze01')['source']==verify(p)['source']
    known,anchor,_,pr=archive()
    assert pr==info['protocol'] and pr['judge']=='deepseek-v4-flash' and pr['upstream']=='ba40af3b9e976f5960c42a15a645c0e9c3a7d718'
    scored={(z['number'],z['digest']):z for z in read(s/'scored.jsonl')}
    rows=[]
    for a,b,c in zip(read(p/'drafts.jsonl'),read(p/'links.jsonl'),read(f/'frozen.jsonl'),strict=True):
        assert a['label']==b['label']==c['label'] and a['digest']==c['digest']==b['digest']==key(a['text'])
        z=scored[b['number'],b['digest']]
        assert z['text']==a['text'] and z['id']==pr['ids'][b['number']-1] and z['q']==b['q']
        assert z['sources']==b['sources'] and z['n']==b['n']
        origin,score=known[(z['id'],z['text'])]
        assert z['score']==score and z['origin']==origin
        rows.append(dict(**b,id=z['id'],origin=origin,score=score,code=c['code'],note=c['note']))
    obs=pairs(rows)
    results=dict(keys=KEYS,counts=Counter(z['code'] for z in rows),flow=Counter(''.join(sorted({t['code'] for t in rows if t['q']==q})) for q in {x['q'] for x in rows}),
        unique=len(rows),missing=sum(x['score'] is None for x in rows),all=summarize(obs),
        uncapped=summarize(pairs([x for x in rows if x['n']<192])),short=summarize(pairs(rows,True)),
        leave_one={t['q']:summarize([u for u in obs if u['q']!=t['q']]) for t in obs},
        remove_model={a:summarize(pairs([z for z in rows if any(k!=a for k in z['sources'])])) for a in verify(CV/'pack01')['sources']})
    write(out/'rows.jsonl',rows);write(out/'pairs.jsonl',obs);save(out/'results.json',results)
    save(out/'done.json',dict(api=0,source=sha(f/'done.json'),scores=sha(s/'done.json'),code=sha(Path(__file__)),hashes={k.name:sha(k) for k in out.iterdir()}))
    print(results['flow'],results['missing'])
    for k in ['all','uncapped','short']:
        v=results[k]
        if v['n']:print(k,v['n'],v['win'],v['tie'],v['loss'],np.round(np.array(v['avg'])[:,4],5),np.round(np.array(v['ci'])[:,4],5))
if __name__=='__main__':run(BASE/sys.argv[1])
