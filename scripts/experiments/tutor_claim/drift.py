"""Diagnose pre-treatment numerical instability, never read response quality."""
from .build import *
import math
def run(o):
    b=o.parent;o.mkdir();d=b/'fit01/result'
    ret=read(b/'fit01/returned.json')
    assert digest(b/'fit01/return.tar')==ret['sha'] and ret['rc']=='0'
    for k,h in read(d/'done.json')['hashes'].items():assert digest(d/k)==h
    g=rows(d/'grad.jsonl');s=rows(d/'steps.jsonl')
    get=lambda data,tag:[x for x in data if x['tag']==tag and x['step']<=2]
    u,v=get(g,'live'),get(g,'static')
    assert len(u)==len(v)==8
    assert all(all(x[k]==y[k] for k in ['step','scale','i','labels']) for x,y in zip(u,v))
    vals=[]
    for r,t in zip(get(s,'live'),get(s,'static')):
        assert r['people']==t['people'] and r['lr']==t['lr']
        vals.append(dict(step=r['step'],diff={k:[r[k],t[k],abs(r[k]-t[k])] for k in ['loss','delta','grad']}))
    assert vals[0]['diff']['grad'][2]>0
    out1=rows(d/'live_round2.jsonl');out2=rows(d/'static_round2.jsonl')
    assert all(x['prompt']==y['prompt'] and x['id']==y['id'] for x,y in zip(out1,out2,strict=True))
    report=dict(same_inputs=True,metrics=vals,same_next=sum(x['tokens']==y['tokens'] for x,y in zip(out1,out2)),n=len(out1),eligible=False)
    print(report);write(o/'result.json',report)
if __name__=='__main__':run(Path(sys.argv[1]))
