"""Offline audit of the unchanged input diagnosis, never a claim about the trained generator."""
import sys
from pathlib import Path
from ..tutor_repair.task import rows,write,add,read
def run(o,out):
    assert read(o/'original01/verified.json')['ok']
    cases=rows(o/'cross01/original.jsonl')
    labels={x['sample_id']:x['target']['diagnosis'] for x in rows(o.parent/'gold_evidence_first/inputs_v1/dev_references.jsonl')}
    assert len(labels)==len(cases)==140
    for arm in ['start','live','fixed','ce','random']:
        gen=rows(o/'original01/result'/(arm+'_A.jsonl'))
        assert [(x['id'],x['prediction']) for x in cases]==[(x['id'],x['prediction']) for x in gen]
    out.mkdir()
    names=['Conceptual Gap','Procedural Error','Recall Failure','Transfer Deficit']
    m=[[0]*5 for _ in names]
    for x in cases:
        val=x['prediction']
        y=labels[x['id']]
        m[names.index(y)][names.index(val) if val in names else 4]+=1
        add(out/'paired.jsonl',dict(id=x['id'],truth=y,prediction=val))
    n=[sum(r) for r in m]
    result=dict(n=n,labels=names,rows='truth',columns=names+['invalid'],matrix=m,
        recall=[m[i][i]/n[i] for i in range(4)],correct=sum(m[i][i] for i in range(4)),
        macro_f1=sum(2*m[i][i]/(n[i]+sum(r[i] for r in m)) for i in range(4))/4,api=0)
    write(out/'summary.json',result)
    print(result)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
