"""Validate source-token prefixes, paired distributions, lineage and free deployment."""
from .trace import *
from ..tutor_order.audit import diagnose
from ..tutor_admit.assess import blind
from ..tutor_claim.audit import verify_output
from collections import Counter
import numpy as np

def bootstrap(ds):
    # Student mean, resampling the current question including all its students.
    sums=Counter();counts=Counter()
    for q,v in ds:sums[q]+=v;counts[q]+=1
    keys=sorted(counts);r=np.random.default_rng(121717)
    k=r.integers(0,len(keys),size=(20000,len(keys)))
    a=np.array([sums[x] for x in keys]);w=np.array([counts[x] for x in keys])
    ci=np.quantile(a[k].sum(1)/w[k].sum(1),[.025,.975])
    return dict(n=len(ds),questions=len(keys),mean=float(a.sum()/w.sum()),ci=ci.tolist())
def inspect(o,stage):
    base=o.parent/stage;d=base/'result';src=o.parent/(stage+'_in')
    assert read(base/'returned.json')==dict(rc='0',sha=digest(base/'return.tar'))
    m=read(src/'manifest.json');c=read(d/'config.json');done=read(d/'done.json')
    assert m['stage']==stage==c['stage'] and c['input']==digest(src/'manifest.json')
    assert m['parent']==c['parent']==digest(START)
    assert done['versions']==m['versions']==versions()
    assert done['entry']==digest(HERE/'trace_worker.py')==digest(base/'worker.py')==m['code']['worker.py']
    assert digest(o.parent/'位置复核.md')==m['plan']==c['plan']
    assert done['penalty']==1.05 and done['batches']==[12,12,7]
    ref=read(o.parent/'fit01/result/config.json')
    for k in ('torch','tf','bf16','peft','code','seed','base','parent'):assert c[k]==ref[k]
    assert c['lr']==done['steps']==done['api']==0
    for path,hashes in [(src,m['files']),(d,done['sha'])]:
        for f,h in hashes.items():assert digest(path/f)==h
    src0,ts=cohort();tok=Tokenizer.from_file(str(TOK))
    assert rows(src/'pool.jsonl')==ts
    for k,path in [('parent','read01/result/parent_F.jsonl'),('live2','cycle02/result/live_F.jsonl')]:
        for t,x,y in zip(src0[:12],rows(A/path)[:12],rows(d/f'replay_{k}.jsonl'),strict=True):
            verify_output(t,y,tok,192);assert x['tokens']==y['tokens']
    loc=locate(o.parent);assert rows(src/'indices.jsonl')==loc
    vs=rows(d/'trace.jsonl');assert len(vs)==720
    models=['parent']+list(m['versions'])
    by={(x['model'],x['location'],x['i']):x for x in vs}
    assert len(by)==720
    free={k+'2':rows(d/(k+'2.jsonl')) for k in ARMS}
    assert all(len(ys)==31 for ys in free.values())
    lookup={}
    for k,ys in dict(parent=rows(o.parent/'fit01/result/plain.jsonl'),**free).items():
        for t,y in zip(ts,ys,strict=True):
            verify_output(t,y,tok,192);lookup[k,t['i']]=y['tokens']
    report={}
    for name in ('opening','follow'):
        subset=[v for v in loc if v['name']==name];arms={}
        for k in models:
            group=[by[k,name,x['i']] for x in subset]
            for x,v in zip(subset,group,strict=True):
                assert v['token']==x['token'] and 0<=v['p']<=1 and v['gap']>=0
            comp={}
            for other in ['parent']+(['fixed'+k[-1],'once'+k[-1],'perm'+k[-1]] if k in ('live2','live3') else []):
                comp[other]=bootstrap([(x['q'],v['p']-by[other,name,x['i']]['p']) for x,v in zip(subset,group,strict=True)])
            rec=dict(n=len(subset),p=sum(v['p'] for v in group)/len(group),top=sum(v['token']==v['best'] for v in group),delta=comp)
            if k=='parent' or k in free:
                rec['reachable']=sum(lookup[k,x['i']][:len(x['prefix'])]==x['prefix'] for x in subset)
                rec['exact_plus_token']=sum(lookup[k,x['i']][:len(x['prefix'])+1]==x['prefix']+[x['token']] for x in subset)
            arms[k]=rec
        report[name]=arms
        print(name,[(k,round(x['p'],3),x['top'],x.get('reachable')) for k,x in arms.items()])
    o.mkdir();write(o/'conditional.json',report);diagnose(o,ts);blind(o,ts,free)
if __name__=='__main__':inspect(Path(sys.argv[1]),sys.argv[2])
