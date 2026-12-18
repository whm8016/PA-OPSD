"""Offline diagnosis only after decision hashes have been committed locally."""
from .panel import *
from .results import pair
import numpy as np

def run(out):
    out.mkdir()
    src=BASE/'diagnosis01'
    d=checked(src)
    assert d['entry']==digest(Path(__file__).with_name('diagnosis.py'))
    for p,h in d['source'].items():assert digest(p)==h
    labels=BASE.parent/'transfer_gate_20261216_r1/eval02/paired.jsonl'
    old=rows(labels)
    classes=sorted({v['gold'] for v in old})
    assert len(classes)==4
    rec=[]
    for i,(x,y) in enumerate(zip(rows(src/'blind.jsonl'),old,strict=True)):
        assert x['old']==y['old'] and x['id']==y['id'] and x['all_second']==y['selected']
        v=dict(id=x['id'],number=i%140+1,q=x['qid'],gold=y['gold'])
        for k in ['old','all_second','proposed']:v[k]=dict(pred=x[k],correct=x[k]==y['gold'])
        rec.append(v)
        add(out/'answers.jsonl',v)
    report={}
    for g,l in [('stage',rec[:140]),('dev',rec[140:])]:
        assert len(l)==140
        st={}
        for k in ['old','all_second','proposed']:
            m=np.zeros((4,4),dtype=int)
            for r in l:m[classes.index(r['gold']),classes.index(r[k]['pred'])]+=1
            tp=m.diagonal()
            st[k]=dict(classes=classes,n=m.sum(1).tolist(),matrix=m.tolist(),recall=(tp/m.sum(1)).tolist(),
                correct=int(m.trace()),macro=float((2*tp/(m.sum(1)+m.sum(0))).mean()))
        st['paired']=pair(l,'old','proposed','correct')
        st['changed']=[v['number'] for v in l if v['old']!=v['proposed']]
        report[g]=st
        print(g,[(a,st[a]['correct'],round(st[a]['macro'],5)) for a in ('old','all_second','proposed')],st['paired'])
    write(out/'stats.json',report)
    write(out/'done.json',dict(code=digest(__file__),labels=digest(labels),decisions=digest(src/'done.json'),api=0,hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
