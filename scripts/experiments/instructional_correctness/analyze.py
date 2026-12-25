"""Offline paired inference for the single IC item. Never modifies a source grade."""
from collections import Counter
from statistics import mean
import sys
import numpy as np
from scipy.stats import spearmanr
from .prepare import NAMES,Path,get,many,digest,messages,save,write,sha,MODEL
from .judge import parse

DIMS=['history_score','strategy_score','coherence_score','comprehension_score']
PAIRS=[('M2','M1'),('M2u','M2'),('M2u','M1'),('ce','demo'),('M2','base'),('M2u','base')]
def rho(x,y):
    if len(set(x))<2 or len(set(y))<2:return None
    return float(spearmanr(x,y).statistic)

def summary(rows):
    valid=[r for r in rows if r['ic'] is not None]
    both=[r for r in valid if r['content'] is not None]
    old=[r for r in rows if r['content'] is not None]
    high=[r for r in old if r['content']>=4]
    high_ok=[r for r in high if r['ic'] is not None]
    low=[r for r in high_ok if r['ic']<=2]
    iv=[r['ic'] for r in valid]
    nulls=len(rows)-len(valid)
    return dict(n=len(rows),q=len(set(r['q'] for r in rows)),n_ic=len(valid),
        status=dict(Counter(r['status'] for r in rows)),
        distribution=[iv.count(i) for i in range(1,6)],
        ic=mean(iv) if iv else None,ic_bounds=[(sum(iv)+v*nulls)/len(rows) for v in [1,5]],
        old_n=len(old),content=mean(r['content'] for r in old) if old else None,
        jointly_valid=len(both),high=len(high),high_valid=len(high_ok),high_low=len(low),
        high_low_ids=[(r['arm'],r['i']) for r in low],
        correlation={d:rho([r['ic'] for r in both],[r[d] for r in both]) for d in [*DIMS,'content']})

def paired(a,b,metric='ic'):
    assert len(a)==len(b) and all((x['id'],x['q'])==(y['id'],y['q']) for x,y in zip(a,b))
    valid=[(x,y) for x,y in zip(a,b) if x[metric] is not None and y[metric] is not None]
    if not valid:return dict(n=0)
    q,indices=np.unique([x['q'] for x,y in valid],return_inverse=True)
    delta=np.array([x[metric]-y[metric] for x,y in valid])
    sums=np.bincount(indices,weights=delta)
    n=np.bincount(indices)
    sample=np.random.default_rng(42).integers(len(q),size=(20000,len(q)))
    bs=sums[sample].sum(axis=1)/n[sample].sum(axis=1)
    bounds=[mean((x[metric] if x[metric]!=None else k)-(y[metric] if y[metric]!=None else 6-k)
                 for x,y in zip(a,b)) for k in [1,5]]
    return dict(n=len(valid),q=len(q),left=mean(x[metric] for x,y in valid),right=mean(y[metric] for x,y in valid),
                mean=float(delta.mean()),ci95=np.quantile(bs,[.025,.975]).tolist(),
                bounds=bounds,wtl=[int(z.sum()) for z in (delta>0,delta==0,delta<0)])

def report(rows):
    parts={k:[r for r in rows if r['arm']==k] for k in NAMES}
    shared=set.intersection(*[{r['id'] for r in v if r['ic']!=None} for v in parts.values()])
    return dict(all=summary(rows),arms={k:summary(v) for k,v in parts.items()},
            shared_n=len(shared),shared_ic={k:mean(r['ic'] for r in v if r['id'] in shared) for k,v in parts.items()} if shared else {},
            pairs={a+'-'+b:{m:paired(parts[a],parts[b],m) for m in ('ic','content')} for a,b in PAIRS})

def collect(p):
    config=get(p/'config.json')
    assert all(sha(p/f)==h for f,h in config['files'].items())
    panel=many(p/'panel.jsonl')
    data={v['uid']:v['data'] for v in many(p/'jobs.jsonl')}
    assert len(data)==len(panel)==840 and all(digest(messages(d))==k for k,d in data.items())
    assert all(len({r['id'] for r in panel if r['arm']==a})==140 for a in NAMES)
    folder=p/'official/calls'
    extra={}
    for j in many(p/'extra.jsonl'):
        files=sorted(folder.glob(j['slot']+'.*.score'))
        if not files:continue
        v=get(files[-1])
        assert v['key']==j['key']
        extra[j['id']]=v['scores']
    calls=list(p.glob('ic*/*.claim')); grades={}
    for f in sorted(p.glob('ic*/*.ok')):
        assert f.stem in data and f.stem not in grades
        raw=get(f.with_suffix('.json'))
        assert get(f.with_suffix('.claim'))['key']==f.stem
        assert raw['model']==MODEL and raw['choices'][0]['finish_reason']=='stop'
        grades[f.stem]=parse(raw['choices'][0]['message']['content'])
        assert grades[f.stem]==get(f)
    ledgers={}
    for group,files in [('IC',calls),('Content',list(folder.glob('*.claim')))]:
        tokens=Counter();fin=Counter();models=Counter()
        for f in files:
            v=f.with_suffix('.json')
            if not v.exists():
                fin['no_response']+=1
                continue
            o=get(v); models[o['model']]+=1
            fin[o['choices'][0]['finish_reason']]+=1
            tokens.update({k:x for k,x in o['usage'].items() if type(x)==int})
        ledgers[group]=dict(calls=len(files),tokens=dict(tokens),finish=dict(fin),models=dict(models))
    assert sum(v['calls'] for v in ledgers.values())<=config['cap']
    for r in panel:
        if r['arm']=='M2u' and r['scores'] is None:r['scores']=extra.get(r['id'])
        s=r['scores']
        if s:assert all(type(s[d])==int and 1<=s[d]<=5 for d in DIMS)
        g=grades.get(r['uid'],{})
        r.update({d:s[d] if s else None for d in DIMS},content=mean(s[d] for d in DIMS) if s else None,
                 ic=g.get('correctness_score'),reason=g.get('reason'),status=g.get('status','failed'))
    return data,panel,ledgers

def analyze(path,tag):
    dest=path.parent/tag;dest.mkdir()
    data,panel,ledger=collect(path)
    assert {f.stem for f in path.glob('ic*/*.claim')}==set(data)
    assert len({f.name.split('.')[0] for f in (path/'official/calls').glob('*.claim')})==140
    result={'ledger':ledger,'code':sha(Path(__file__)),'config':sha(path/'config.json')}
    for k,flag in [('all',None),('text',False),('image',True)]:
        result[k]=report([r for r in panel if flag==None or r['image']==flag])
    save(dest/'results.json',result)
    write(dest/'scores.jsonl',panel)
    write(dest/'high_low.jsonl',[dict(r,**data[r['uid']]) for r in panel if (r['content'] or 0)>=4 and (r['ic'] or 6)<=2])
    write(dest/'missing.jsonl',[dict(r,**data[r['uid']]) for r in panel if r['content']==None or r['ic']==None])
    print(ledger)
    for a,m in result['all']['arms'].items():print(a,m['ic'],m['n_ic'],m['content'],m['old_n'])
if __name__=='__main__':analyze(Path(sys.argv[1]),sys.argv[2])
