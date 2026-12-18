"""Local diagnosis-only audit, never receives text from the judge."""
from ..time_binding.pack import *
from .panel import BASE
from ..math_weight.pack import verify
from ..harness.novelty.pack import BASE as HF
def run(out,stage):
    out.mkdir()
    o=BASE/stage/'result'
    verify(o)
    labels=read(HF/'eval02/paired.jsonl')
    gold={t['id']:t['gold'] for t in labels}
    classes=sorted(set(gold.values()))
    assert len(classes)==4 and len(gold)==280
    groups=['repair_dev','preserve_dev']
    if stage.startswith('smoke'):groups.append('parent')
    dev=read(BASE/'panel01/dev.jsonl')
    if stage.startswith('smoke'):dev=dev[:16]
    stats={}
    for g in groups:
        rows=read(o/(g+'.jsonl'))
        matrix=[[0]*4 for _ in classes]
        details=[]
        for t,v in zip(dev,rows,strict=True):
            assert t['id']==v['id'] and t['prompt']==v['prompt'] and t['prediction']==v['prediction']
            label=gold[t['id']]
            matrix[classes.index(label)][classes.index(v['prediction'])]+=1
            details.append(dict(id=t['id'],q=t['q'],gold=label,prediction=v['prediction'],empty=not v['content']))
        write(out/(g+'.jsonl'),details)
        n=[sum(z) for z in matrix]
        TP=[matrix[i][i] for i in range(4)]
        f1=[2*h/max(1,k+sum(row[i] for row in matrix)) for i,(h,k) in enumerate(zip(TP,n))]
        stats[g]=dict(classes=classes,counts=n,recall=[h/k if k else None for h,k in zip(TP,n)],
            matrix=matrix,correct=sum(TP),total=sum(n),macro=sum(f1)/4,empty=sum(x['empty'] for x in details))
    assert stats['repair_dev']==stats['preserve_dev']
    print(stats['repair_dev'])
    save(out/'results.json',dict(api=0,stats=stats,gold=sha(HF/'eval02/paired.jsonl'),run=sha(o/'done.json')))
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1],sys.argv[2])
