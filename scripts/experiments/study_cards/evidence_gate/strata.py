"""Local diagnosis-only join by sample ID. Retain the exact writer prompt."""
from .panel import *
from collections import Counter
import numpy as np
def run(out):
    out.mkdir()
    assert verify(BASE/'compare01')['source']==sha(BASE/'fit01/result/done.json')
    writers=read(BASE/'compare01/paired.jsonl')
    labels=read(BASE/'diagnose_fit01/paired_dev.jsonl')
    assert load(BASE/'diagnose_fit01/results.json')['run']==sha(BASE/'fit01/result/done.json')
    h=BASE.parent/'harness_release_20261216_r2/public.jsonl'
    pool=read(h);remote={z['id']:z for z in pool}
    assert len(remote)==len(pool)==280
    classes=sorted(set(t['gold'] for t in labels))
    reports={}
    for name in ['baseline','prediction']:
        mat=np.zeros((4,4),int)
        for t in labels:
            z=remote[t['id']]
            assert t['prediction']==z['baseline']
            mat[classes.index(t['gold']),classes.index(z[name])]+=1
        reports[name]=dict(classes=classes,n=int(mat.sum()),correct=int(mat.trace()),macro=(2*mat.diagonal()/(mat.sum(0)+mat.sum(1))).mean(),
           support=mat.sum(1).tolist(),recall=(mat.diagonal()/mat.sum(1)).tolist(),matrix=mat.tolist())
    assert [reports[g]['correct'] for g in ['baseline','prediction']]==[111,113]
    rows=[]
    for v,y in zip(writers,labels,strict=True):
        assert v['id']==y['id'] and v['q']==y['q']
        h1=remote[v['id']]
        rows.append(dict(number=v['number'],q=v['q'],id=v['id'],writer=h1['baseline'],alt=h1['prediction'],gold=y['gold'],
            empty=v['already_empty'],joint=v['paired']['metrics']['joint'],strict=v['paired']['metrics']['strict'],
            mentions=not v['paired']['metrics']['no_either'],examples=[v['paired'][k]['text'] for k in ('empty2','empty7')]))
    write(out/'items.jsonl',rows)
    groups={}
    for a in classes+['all']:
        g=[t for t in rows if not t['empty'] and (t['writer']==a or a=='all')]
        v=[z for z in g if z['mentions']]
        groups[a]=dict(n=len(g),questions=len({x['q'] for x in g}),mentioned=len(v),affected_questions=len({x['q'] for x in v}),
            correct=sum(t['gold']==t['writer'] for t in v),same_label=sum(t['writer']==t['alt'] for t in v),
            joint=sum(t['joint'] for t in g),strict=sum(t['strict'] for t in g))
    print(groups['all'],groups['Recall Failure'])
    save(out/'results.json',dict(groups=groups,diagnosis=reports))
    save(out/'done.json',dict(source=sha(BASE/'compare01/done.json'),alt=sha(h),api=0,code=sha(Path(__file__)),hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
