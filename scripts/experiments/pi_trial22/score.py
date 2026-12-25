"""Grade only the existing retain readout via original LongTutor Content function."""
from .run import *
from ..dk_teacher128.grade import execute,last,budget,deck
from collections import Counter
from sklearn.metrics import confusion_matrix,classification_report
import random
out=O/sys.argv[1]
assert not ctypes.windll.kernel32.GetConsoleWindow()
def go():
    dev=rows(D/'pack02/retain/dev.jsonl')
    path=D/'train02_retain_formal/result/generate/responses.jsonl'
    assert sha(path)=='3ce07c69b7f79bf06811322db23aad7b2d3a6759077451028e23c571e0089104'
    assert sha(A/'adapter_model.safetensors')==PIN
    y=rows(path)
    assert len(dev)==len(y)==140
    ref={r['key']:r for r in rows(B/'harness_review_20261222_r1/measure01/dev.jsonl')}
    preds=[];labels=[]
    for x,v in zip(dev,y,strict=True):
        assert x['id']==v['id'] and x['prediction']==v['prediction']==ref[x['id']]['oldDiagnosis']
        preds.append(x['prediction']);labels.append(ref[x['id']]['label'])
    names=sorted(set(labels))
    diag=dict(names=names,matrix=confusion_matrix(labels,preds,labels=names).tolist(),
        report=classification_report(labels,preds,output_dict=True,zero_division=0),correct=sum(a==b for a,b in zip(labels,preds)))
    dump(out/'diagnosis.json',diag)
    print(diag)
    dump(out/'source.json',dict(responses=sha(path),parent=PIN,entry=sha(Path(__file__)),ids=[r['id'] for r in dev]))
    def batch(sc,refs):
        jobs=[]
        indexed={r['_key']:r for r in refs}
        assert set(indexed)=={x['id'] for x in y}
        for i,x in enumerate(y):
            a=sc._norm_text(x['content']);b=sc._norm_text(indexed[x['id']]['content'])
            jobs.append(dict(id=x['id'],slot=f"retain_{i:03}",pred=a,gold=b,key=deck.bind(sc,a,b)))
        save(out/'jobs.jsonl',jobs)
        random.Random(42).shuffle(jobs)
        return [('retain',jobs)]
    execute(out,150,10,batch)
    c=out/'calls';jobs=rows(out/'jobs.jsonl')
    raw=[last(j,c) for j in jobs]
    assert all(not u or u['key']==j['key'] for j,u in zip(jobs,raw))
    scores=[r['scores'] for r in raw if r.get('scores')]
    usage=Counter()
    for f in c.glob('*.json'):
        usage.update({k:v for k,v in (read(f).get('usage') or {}).items() if type(v)==int})
    save(out/'results.jsonl',[dict(**j,result=r) for j,r in zip(jobs,raw)])
    vals=[statistics.mean(v[k] for k in ('history_score','strategy_score','coherence_score','comprehension_score')) for v in scores]
    dump(out/'summary.json',dict(n=140,ok=len(vals),requests=budget(c),usage=dict(usage),
        bounds=[(sum(vals)+(140-len(vals))*m)/140 for m in [1,5]],
        means={k:statistics.mean(r[k] for r in scores) for k in scores[0]} if scores else {}))
try:go()
except BaseException:dump(out/'status.json',dict(ok=False));raise
dump(out/'status.json',dict(ok=True))
