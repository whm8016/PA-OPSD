"""Post hoc low-cost controls for one-step trajectory transfer; no learned model."""
import math,sys
from collections import Counter
from scipy.stats import spearmanr
from ..tutor_repair.task import read,rows,write,add,Path,digest
from .objective import suffix

def delta(t,n):
    d=Counter()
    for key,sign in [('chosen',1),('rejected',-1)]:
        _,_,y=suffix(t,key)
        for ix in range(len(y)-n+1):
            d[tuple(y[ix:ix+n])]+=sign/(len(y)-n+1)
    return d
def cosine(a,b):
    def norm(f):return math.sqrt(sum(v*v for v in f.values()))
    return sum(v*b[k] for k,v in a.items())/(norm(a)*norm(b))
def run(o):
    b=o.parent;src=b/'score01'
    assert read(src/'summary.json')['sha']==digest(src/'all.jsonl')
    data=[t for t in rows(src/'all.jsonl') if t['disjoint']]
    ts={t['i']:t for t in rows(b/'panel01/fit.jsonl')}
    grads={t['i']:t['grad'] for t in rows(b/'influence01/grads.jsonl')}
    o.mkdir()
    for v in data:
        i,j=v['i'],v['j']
        v['all_up']=1
        v['within']=1 if v['k'][0]==v['k'][1] else -1
        for n in [1,2,3]:
            cs=cosine(delta(ts[i],n),delta(ts[j],n))
            v['token'+str(n)]=cs
            v['token'+str(n)+'_scaled']=cs*grads[j]
        add(o/'raw.jsonl',v)
    result={}
    for k in ['all_up','within','token1','token2','token3','token1_scaled','token2_scaled','token3_scaled','cosine','pred']:
        x=[v[k] for v in data]
        result[k]=dict(n=len(data),ties=sum(s==0 for s in x),
                       correct=sum(v['delta']*v[k]>0 for v in data),
                       stable=sum(v['delta']*v[k]>0 and v['other']*v[k]>0 for v in data),
                       rho=float(spearmanr(x,[v['delta'] for v in data]).statistic) if len(set(x))>1 else None)
    print(result);write(o/'result.json',result)
if __name__=='__main__':run(Path(sys.argv[1]))
