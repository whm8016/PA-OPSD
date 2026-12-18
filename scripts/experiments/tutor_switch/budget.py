"""Evaluate fixed-count rankings separately when the positive-margin set is empty."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binomtest
from .fit import rows,load,dump,write,digest
from .score import bounds,boot

def run(out):
    out.mkdir();root=out.parent
    result={}
    for pool in ['seven','six']:
        d=rows(root/f'fit02/{pool}.jsonl');s=rows(root/f'match01/{pool}.jsonl')
        ret=rows(root/f'retain02/{pool}.jsonl')
        ref=[a['choice']['full_sd'][0] for a in ret]
        n=sum(i>0 for i in ref)
        q=[t['q'] for t in d];a=np.array([t['values'] for t in s])
        ix=np.arange(len(d));logs=[]
        r={}
        for k in ['full_sd','prm','last','raw_sd','length','full']:
            gains=[]
            for i,(t,z) in enumerate(zip(d,s,strict=True)):
                assert t['i']==z['i']==ret[i]['i']
                y=z['scores'][k]
                ok=[j for j in t['eligible'] if t['hash'][j]!=t['hash'][0]]
                if ok:
                    j=max(ok,key=lambda j:y[j])
                    gains.append((y[j]-y[0],i,j))
            p=np.zeros(len(d),int)
            selected=sorted(gains,key=lambda x:-x[0])[:n]
            for val,i,j in selected:p[i]=j
            assert sum(p!=0)==n
            if k=='full_sd':assert p.tolist()==ref
            chosen=a[ix,p]
            delta=chosen-a[:,0]
            e=dict(switch=n,nonpositive=sum(int(z[0]<=0) for z in selected),chosen=selected,
                   delta=[boot(q,y) for y in delta.T[:2]])
            if pool=='seven':
                pair=a[ix,ref]-chosen
                e.update(total=chosen.sum(0).tolist(),up=np.maximum(delta,0).sum(0).tolist(),down=np.maximum(-delta,0).sum(0).tolist())
                if k=='full_sd':
                    b=[sum(delta[i,1] for i,v in enumerate(q) if v==key) for key in set(q)]
                    e['exact_q_sign_two_sided']=binomtest(sum(x>0 for x in b),sum(x!=0 for x in b)).pvalue
            else:
                pair=[]
                for t,j,h in zip(rows(root/'score02/six.jsonl'),ref,p,strict=True):
                    lo,hi=bounds(dict(source={'a':t['arms'][j],'b':t['arms'][h]},scores=t['score']),{'a':1,'b':-1})
                    pair.append([lo[4],hi[4]])
                pair=np.array(pair)
                e.update(absolute=[np.mean([bounds(dict(source={'k':t['arms'][j]},scores=t['score']),{'k':1})[u][4]
                        for t,j in zip(rows(root/'score02/six.jsonl'),p,strict=True)]) for u in [0,1]])
            e['full_sd_minus_this']=[boot(q,z) for z in pair.T[:2]]
            r[k]=e
            print(pool,k,n,e['nonpositive'],e.get('total',np.round([z[0] for z in e['delta']],5)),e.get('down',''),np.round(e['full_sd_minus_this'][0],4))
            logs.append(dict(method=k,choices=p.tolist(),people=[t['i'] for t in d]))
        result[pool]=r
        write(out/f'{pool}.jsonl',logs)
    dump(out/'done.json',dict(entry=digest(Path(__file__)),results=result,hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
