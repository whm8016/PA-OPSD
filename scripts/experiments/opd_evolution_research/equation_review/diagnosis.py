"""Diagnosis-only offline replay. Labels never leave this local stage."""
from .common import *
from .. import BASE,PARENT,PANEL,START
from collections import Counter

def met(rows,labels):
    # Last column preserves unrecognised and missing outputs.
    m=[[0 for k in range(5)] for _ in labels]
    for t in rows:
        i=labels.index(t['target'])
        j=labels.index(t['prediction']) if t['prediction'] in labels else 4
        m[i][j]+=1
    tp=sum(m[i][i] for i in range(4))
    n=len(rows)
    support=[sum(r) for r in m]
    freq=[sum(r[i] for r in m) for i in range(4)]
    f1=[2*m[i][i]/(support[i]+freq[i]) if support[i]+freq[i] else 0 for i in range(4)]
    recall=[m[i][i]/support[i] if support[i] else None for i in range(4)]
    return dict(n=n,labels=labels,columns=labels+['missing_or_invalid'],support=support,recall=recall,
                f1=f1,macro_f1=sum(f1)/4,tp=tp,accuracy=tp/n,empty=sum(r[4] for r in m),confusion=m)

def run(out):
    raw=PARENT/'generate/responses.jsonl'
    inp=PANEL/'dev.jsonl'
    refs=BASE/'gold_evidence_first/inputs_v1/dev_references.jsonl'
    labels=read(BASE/'bridge_opd_20261213_r3/diagnosis.json')['labels']
    stamp=read(PARENT/'verified.json')
    assert sha(raw)==stamp['sha256'] and stamp['adapter']==START
    assert sha(inp)==read(PANEL/'manifest.json')['hashes']['dev']
    assert len(set(labels))==len(labels)==4
    people=rows(prior('replica01','samples.jsonl'))[-140:]
    answers={x['id']:x for x in rows(raw)}
    public={x['id']:x for x in rows(inp)}
    truth={x['sample_id']:x['target']['diagnosis'] for x in rows(refs)}
    assert len(answers)==len(people)==len(public)==len(truth)==140
    assert set(answers)==set(truth)==set(public)=={x['id'] for x in people}
    dev={z['u']:z for z in rows(use('panel01','ext.jsonl')) if z['i']<0 and z['partition']=='dev'}
    assert len(dev)==29
    total=[]
    for person in people:
        k=person['id'];pred=answers[k]['prediction']
        assert pred==public[k]['prediction'] and '预测诊断：'+pred in public[k]['public'][-1]['content']
        u=person['u'];q=person['current']
        assert ('当前题\n['+q+']') in public[k]['public'][-1]['content']
        if u in dev:assert dev[u]['q']==q
        total.append(dict(u=u,q=q,prediction=pred,target=truth[k],covered=u in dev))
    lines(out/'samples.jsonl',total)
    summary=dict(name='诊断单项离线复核',source=str(raw),adapter=START,api=0,
             hashes={str(p):sha(p) for p in [raw,inp,refs]},all=met(total,labels),
             eligible=met([x for x in total if x['covered']],labels))
    write(out/'verified.json',summary);print(summary['all'],summary['eligible'])
