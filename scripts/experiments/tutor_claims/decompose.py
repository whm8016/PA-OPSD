"""Decompose word choice versus record sensitivity. No calibration or new generation."""
import sys
from pathlib import Path
import numpy as np
from ..tutor_repair.task import rows,write,read

def summarize(xs):
    n=len(xs)//2
    y=np.array([r['signs'] for r in xs],float)
    assert y.shape==(2*n,4)
    pos=np.array([x['ce'][::2] for x in xs])
    neg=np.array([x['ce'][1::2] for x in xs])
    assert pos.shape==(2*n,4,3) and neg.shape==(2*n,4,2)
    def report(s):
        corrected=(s*y).reshape(2,n,2,2)
        return dict(gap=float(2*corrected.mean()),
             per_student=int((corrected.sum(3)>0).all((0,2)).sum()),
             per_old=int((corrected.sum(2)>0).all((0,2)).sum()),
             interaction=int((corrected.mean((2,3))>0).all(0).sum()),
             n=n,mean_at_correct=float(s[y>0].mean()),mean_at_error=float(s[y<0].mean()))
    res={}
    for mode in ('mean','total','branch'):
        a,b=(pos.mean(2),neg.mean(2)) if mode=='mean' else (pos.sum(2),neg.sum(2)) if mode=='total' else (pos[:,:,1],neg[:,:,1])
        val=dict(affirm=report(-a),avoid_negative=report(b),relative=report(b-a))
        assert abs(val['affirm']['gap']+val['avoid_negative']['gap']-val['relative']['gap'])<1e-6
        val['relative']['prefer_positive']=int((b>a).sum())
        res[mode]=val
    res['common_token_max_delta']=float(abs(pos[:,:,0]-neg[:,:,0]).max())
    return res

def run(o,which,out):
    out.mkdir()
    if which=='cpu_parent01':names=['start'];p=o/which
    else:
        assert read(o/which/'verified.json')['ok']
        names=['start','live','fixed']
        p=o/which/'result'
    result={}
    for k in names:
        x,t=[rows(p/(k+str(i)+'.jsonl')) for i in [0,1]]
        assert len(x)==len(t)==73
        assert all(b['key']==d['key'] and b['signs']==d['signs'] for b,d in zip(x,t,strict=True))
        result[k]=summarize(x+t)
        print(k,[(n,round(v['gap'],3),v['per_student'],v['per_old'],v['interaction']) for n,v in result[k]['mean'].items()])
    write(out/'summary.json',result)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
