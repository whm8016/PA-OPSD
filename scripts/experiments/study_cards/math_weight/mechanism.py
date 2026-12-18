"""Conditioned preference probe and reference changes on original no-privilege prompts."""
from .pack import *
from ..lesson_rank.pack import OLD
import numpy as np

def stats(items,questions):
    y=np.asarray(items,dtype=float)
    assert np.isfinite(y).all()
    keys=sorted(set(questions))
    group=np.array([[q==k for q in questions] for k in keys],dtype=float)
    samples=np.random.default_rng(42).multinomial(len(keys),[1/len(keys)]*len(keys),10000)
    den=samples@group.sum(1)
    trials=samples@(group@y)/den
    return dict(n=len(y),q=len(keys),mean=float(y.mean()),interval=np.quantile(trials,[.025,.975]).tolist(),
        positive=int((y>0).sum()),tie=int((y==0).sum()),negative=int((y<0).sum()))

def run(out,stage,audit):
    out.mkdir()
    src=BASE/stage/'result';p=BASE/'panel01'
    check=load(BASE/audit/'verified.json')
    assert check['stage']==stage and check['done']==sha(src/'done.json')
    assert verify(src)['inputs']==sha(p/'manifest.json')==check['panel']
    arms=('parent','equal','math')
    items=read(p/'held.jsonl')
    results=[read(src/(f+'.jsonl')) for f in ('held_parent','equal_held','math_held')]
    assert len(items)==27
    paired=[]
    for x,*vals in zip(items,*results,strict=True):
        v,w=x['options'];sign=int(v['math']>w['math'])-int(v['math']<w['math'])
        entry=dict(id=x['id'],q=x['q'],sign=sign)
        for name,r in zip(arms,vals):
            assert x['id']==r['id'] and x['q']==r['q']
            z,t=r['vals']
            assert z['target']==v['tokens'][x['k']] and t['target']==w['tokens'][x['k']]
            entry[name]={key:sign*(t[key]-z[key]) for key in ('ce','first')}
            entry[name]['win']=int(entry[name]['ce']>0)+.5*(entry[name]['ce']==0)
        paired.append(entry)
    write(out/'held.jsonl',paired)
    results={}
    for key in ('ce','first','win'):
        results[key]={}
        for a,b in [('math','equal'),('equal','parent'),('math','parent')]:
            results[key][a+'_'+b]=stats([t[a][key]-t[b][key] for t in paired],[t['q'] for t in paired])
    dev=read(p/'dev.jsonl')
    old=OLD/'uniform/generate/responses.jsonl'
    assert sha(old)==load(p/'manifest.json')['dev']
    raw=[read(old)]+[read(src/(k+'_dev.jsonl')) for k in arms[1:]]
    records=[]
    for x,*vals in zip(dev,*raw,strict=True):
        entry=dict(id=x['id'],q=x['q'])
        for name,r in zip(arms,vals):
            assert x['id']==r['id'] and x['prompt']==r['prompt'] and x['prediction']==r['prediction']
            entry[name]=dict(**status(x,r['content']),text=r['content'],n=len(r['tokens']),cap=len(r['tokens'])==192,
                unfinished=(r['tokens'] or [None])[-1]!=151645)
        records.append(entry)
    write(out/'free.jsonl',records)
    results['free']={a:{k:sum(t[a][k] for t in records) for k in ['hit','wrong','safe','silent','outside','conflict','cap','unfinished','n']} for a in arms}
    results['common']={a+'_'+b:sum(t[a]['text']==t[b]['text'] for t in records) for a,b in combinations(arms,2)}
    results['same_refs']={a+'_'+b:sum(t[a]['refs']==t[b]['refs'] for t in records) for a,b in combinations(arms,2)}
    results['held_votes']={a:sum(x[a]['win'] for x in paired) for a in arms}
    save(out/'results.json',results)
    print(results['ce']['math_equal'],results['first']['math_equal'],results['free'],results['common'])
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1],*sys.argv[2:])
