"""Offline four-class evaluation of frozen stage and dev predictions."""
from .pack import *
from .fit import arrays,build,rules,METHODS,GRID
from ..audit import macro
import joblib
from collections import Counter
from threadpoolctl import threadpool_limits

def metrics(rows,labels):
    z=macro(rows,labels)
    matrix=np.zeros((4,4),int)
    for r,y in zip(rows,labels,strict=True):matrix[LABELS.index(r['gold']),LABELS.index(y)]+=1
    assert np.trace(matrix)==z['correct'] and matrix.sum()==140
    z.update(order=LABELS,matrix=matrix.tolist(),recall=(matrix.diagonal()/matrix.sum(1)).tolist(),
             changed=sum(r['old']!=y for r,y in zip(rows,labels)))
    return z
def run(out):
    out.mkdir()
    model=BASE/'fit01'
    assert verify(model)['code']==sha(Path(__file__).with_name('fit.py'))
    assert verify(BASE/'input01')['code']==sha(Path(__file__).with_name('pack.py'))
    preds=read(model/'predictions.jsonl')
    pub=read(BASE/'input01/public.jsonl')[420:]
    orig=read(REL/'public.jsonl')
    m=joblib.load(model/'model.joblib')
    train=load(model/'training.json')
    for k,fit in m['models'].items():
        proof=train['results'][k]
        assert fit.C==GRID[int(np.argmax(proof['cv']))]
    for i,(z,r) in enumerate(zip(pub,preds,strict=True)):
        assert r['base']==orig[i]['prediction'] and r['id']==orig[i]['id']==z['id']
        views=[]
        for key in ['hist','full']:
            x,_=build(arrays([z],key),None,m['transform'])
            views.append({k:T if float((x[k]@f.coef_.T)[0,0]+f.intercept_[0])>0 else P for k,f in m['models'].items()})
        assert views[0]==r['binary'] and r['choices']==rules(r['base'],views[0],views[1]['combined'])
    stage=read(src/'stage2.jsonl')
    dev=read(src/data.DEV_REFERENCES)
    truth=[(r['sample_id'],data.assistant_target(r)['diagnosis']) for r in stage]+[(r['sample_id'],r['target']['diagnosis']) for r in dev]
    assert len(truth)==len(preds)==280
    for (sid,y),r in zip(truth,preds,strict=True):
        assert r['id']==sid and y in LABELS
        r.update(old=r['base'],gold=y)
    report={}
    for name,group in [('stage',preds[:140]),('dev',preds[140:])]:
        report[name]={}
        for key in ['released',*METHODS,'agree']:
            proposed=[r['base'] if key=='released' else r['choices'][key] for r in group]
            score=metrics(group,proposed)
            assert key not in report[name]
            report[name][key]=score
            print(name,key,score['correct'],round(score['macro_f1'],5),score['matrix'][3],score['changed'])
    assert report['dev']['released']['correct']==113 and report['stage']['released']['correct']==111
    assert all(len(panel)==6 for panel in report.values())
    write(out/'paired.jsonl',preds)
    save(out/'results.json',report)
    save(out/'done.json',dict(code=sha(Path(__file__)),input=sha(model/'done.json'),api=0,
                        hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':
    assert __debug__
    with threadpool_limits(1):run(BASE/sys.argv[1])
