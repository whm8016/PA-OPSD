"""Local check of fixed upstream labels. Never import this file on the GPU."""
from .plan import *
from ..tutor_repair.task import date
def run(o):
    o.mkdir();b=o.parent
    gold_path=PRE.parent/'tutor_distance_20261217_r1/score01/paired.jsonl'
    fixed={t['id']:t for t in rows(PRE/'panel01/dev.jsonl')}
    assert len(fixed)==140 and digest(PRE/'panel01/dev.jsonl')==read(PRE/'panel01/manifest.json')['files']['dev.jsonl']
    local=[t for t in rows(gold_path) if t['id'] in fixed]
    assert len(local)==140 and all(t['writer']==fixed[t['id']]['prediction'] for t in local)
    key={t['id']:t['gold'] for t in local};assert len(key)==140
    labels=['Conceptual Gap','Procedural Error','Recall Failure','Transfer Deficit']
    bank=b/'short01_in';primary=rows(bank/'dev.jsonl');extra=rows(bank/'extra.jsonl');ts=primary+extra;tr=rows(bank/'train.jsonl')
    train=exposed([e for t in tr for e in elements(t)])
    fit_ids={t['i'] for j in (1,2,3) for t in read(PRE/f'fit01/result/live{j}_examples.json')}
    fit=exposed([e for t in rows(PRE/'panel01/train.jsonl') if t['i'] in fit_ids for e in elements(t)])
    assert all(t==fixed[t['id']] for t in ts)
    assert not any(hits(e,train) for t in ts for e in elements(t))
    assert not any(hits(elements(t)[0],fit) for t in ts)
    assert all(date(z)<date(elements(t)[0]) for t in ts+tr for z in elements(t)[1:])
    report=dict(classes=labels,api=0,source=digest(gold_path),prior_history_overlap=[t['i'] for t in ts if any(hits(e,fit) for e in elements(t)[1:])])
    for name,vs in [('short',ts[:12]),('fit',ts),('extra',extra),('primary',primary),('full',list(fixed.values()))]:
        mat=[[0]*4 for k in labels]
        for t in vs:
            y=key[t['id']];guess=t['prediction']
            mat[labels.index(y)][labels.index(guess)]+=1
            if name=='fit':add(o/'matched.jsonl',dict(id=t['id'],i=t['i'],y=y,prediction=guess))
        cnt=list(map(sum,mat));tp=[v[j] for j,v in enumerate(mat)]
        F=[2*t/max(1,a+sum(c)) for t,a,c in zip(tp,cnt,zip(*mat))]
        result=dict(n=len(vs),matrix=mat,count=cnt,correct=sum(tp),recall=[t/n if n else None for t,n in zip(tp,cnt)],macro=sum(F)/4)
        print(name,result);report[name]=result
    assert report['full']['correct']==111
    write(o/'report.json',report)
if __name__=='__main__':run(Path(sys.argv[1]))
