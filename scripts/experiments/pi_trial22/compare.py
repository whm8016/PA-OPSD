"""Question cluster bootstrap for teacher-forced probes. CPU only."""
from .run import *
import numpy as np
o=O/sys.argv[1];o.mkdir()
src=O/'probe02';r=O/'probe02_p128'
assert read(r/'verified.json')['n']==128
fit=rows(src/'fit.jsonl');dev=rows(src/'dev.jsonl')
def q(t):return t['public'][1]['content'].splitlines()[1]
def body(t):return t['public'][1]['content'].split('知识点:')[0].split(']\n')[1]
for f in [q,body,lambda t:t['id'].split('||')[0]]:
    assert set(map(f,fit)).isdisjoint(map(f,dev))
groups=sorted(set(map(q,fit)))
assert len(groups)==57 and len(set(map(q,dev)))==92
from ..expert21 import encode
old=rows(B/'reliable128_20261221_r1/final01/fit.jsonl')
a=rows(r/'result/results.jsonl')
per=[];idx=[];freq={}
for x,y,z in zip(fit,a,old,strict=True):
    assert x['id']==y['id']==z['id']
    assert y['targets']==encode(x['content'])+[151645]
    assert set(records(z['public']))<=set(records(x['public']))
    idx.append(groups.index(q(x)))
    for t in y['tests']:
        freq[t['pick']]=freq.get(t['pick'],0)+1
    per.append(dict(id=x['id'],qid=q(x),strategy_changed=x['prediction']!=z['prediction'],
        **{k:statistics.mean(v) for k,v in y['loss'].items()}))
save(o/'paired.jsonl',per)
rng=np.random.default_rng(42);w=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=20000)[:,idx]
summary={}
for k in ['evidence','math','combined']:
    delta=np.array([x[k]-x['public'] for x in per])
    boot=(w@delta)/w.sum(axis=1)
    summary[k]=dict(diff=delta.mean(),ci=np.quantile(boot,[.025,.975]).tolist(),
        wins=int(sum(delta<0)),ties=int(sum(delta==0)),losses=int(sum(delta>0)))
dump(o/'summary.json',dict(results=summary,format=freq,overlap=0,questions=[57,92],strategy_changed=sum(t['strategy_changed'] for t in per),
    n=128,seed=42,nboot=20000,source=sha(r/'result/results.jsonl'),script=sha(Path(__file__))))
print(read(o/'summary.json'))
