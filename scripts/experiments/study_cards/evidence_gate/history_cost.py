"""Exploratory accounting of grade differences, not a causal mediation estimate."""
from .panel import BASE,read,load,save,write,sha,verify,Path,sys
from ..harness.cross_scores import bounds
import numpy as np

def run(out):
    p=BASE/'model_stats01';f=BASE/'audit_full01'
    assert verify(BASE/'sensitivity01')['source']['paired.jsonl']==sha(p/'paired.jsonl')
    assert load(f/'verified.json')['hashes']['paired.jsonl']==sha(f/'paired.jsonl')
    groups={};details=[]
    for x,t in zip(read(f/'paired.jsonl'),read(p/'paired.jsonl'),strict=True):
        assert x['id']==t['id']
        a,b=x['paired'],x['uniform']
        same=a['safe'] and b['safe'] and a['refs']==b['refs']
        tag='same' if same else 'other'
        h='corrected' if b['stale'] and not a['stale'] else 'remaining'
        d=bounds(t,{'paired':1,'uniform':-1})
        labels=['all',tag,h,'early_'+str(int(b['early']))+str(int(a['early']))]
        if same:labels.append('same_'+h)
        for k in labels:groups.setdefault(k,[]).append(d)
        details.append(dict(number=x['number'],q=x['q'],subsets=labels,history=[v[0] for v in d]))
    results={}
    for k,v in groups.items():
        values=np.array(v)
        results[k]=dict(n=len(v),history=values[:,:,0].mean(0).tolist(),contribution=(values[:,:,0].sum(0)/140).tolist(),
            mean=values[:,:,4].mean(0).tolist())
    for names in [('same','other'),('corrected','remaining')]:
        assert np.allclose(np.sum([results[k]['contribution'] for k in names],axis=0),results['all']['history'])
    out.mkdir()
    save(out/'summary.json',results)
    write(out/'rows.jsonl',details)
    save(out/'done.json',dict(code=sha(Path(__file__)),api=0,source=sha(p/'paired.jsonl'),hashes={f.name:sha(f) for f in out.iterdir()}))
    for k,v in results.items():print(k,v['n'],np.round(v['history'],4),np.round(v['contribution'],4),np.round(v['mean'],4))
if __name__=='__main__':run(BASE/sys.argv[1])
