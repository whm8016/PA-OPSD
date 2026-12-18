"""Recreate the refinement from the first two public messages and released prediction."""
from .fit import *

def predict(model,p,baseline):
    assert baseline in LABELS
    z=public_case(dict(sample_id=p['sample_id'],messages=p['messages'][:2]))
    ms,_=build(arrays([z]),None,model['transform'])
    more,_=build(arrays([z],'full'),None,model['transform'])
    labels={k:T if f.predict(ms[k])[0] else P for k,f in model['models'].items()}
    full=T if model['models']['combined'].predict(more['combined'])[0] else P
    return rules(baseline,labels,full)

def run(out):
    out.mkdir()
    assert verify(BASE/'fit01')['input']==sha(BASE/'input01/done.json')
    chk=verify(BASE/'eval02')
    m=joblib.load(BASE/'fit01/model.joblib')
    dev=read(src/'stage2.jsonl')+read(src/data.DEV_PROMPTS)
    predictions=[]
    for p,old in zip(dev,read(REL/'public.jsonl'),strict=True):
        public=dict(sample_id=p['sample_id'],messages=p['messages'][:2])
        assert public['sample_id']==old['id'] and len(public['messages'])==2
        predictions.append(predict(m,public,old['prediction']))
    assert len(predictions)==280
    assert predictions==[r['choices'] for r in read(BASE/'fit01/predictions.jsonl')]
    before=load(BASE/'eval01/results.json')
    final=load(BASE/'eval02/results.json')
    assert all(final[k][j if j!='base' else 'released']==s for k,v in before.items() for j,s in v.items())
    assert sha(BASE/'eval01/paired.jsonl')==sha(BASE/'eval02/paired.jsonl')
    write(out/'public.jsonl',predictions)
    save(out/'done.json',dict(code=sha(Path(__file__)),api=0,n=len(predictions),verified=chk['hashes'],
                    hashes={'public.jsonl':sha(out/'public.jsonl')}))
    print('complete',len(predictions))
if __name__=='__main__':
    assert __debug__
    with threadpool_limits(1):run(BASE/sys.argv[1])
