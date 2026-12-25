"""Replay OOF from public input and verify that private fields have no effect."""
from .exact_revised import *
import sys

def verify(folder,out):
    inputs=rows(PUBLIC/'public.jsonl')
    expected=rows(folder/'train.jsonl')+rows(folder/'dev.jsonl')
    assert len(expected)==len(inputs)==560
    dump(out/'config.json',dict(source=sha(PUBLIC/'public.jsonl'),fit=sha(folder/'config.json'),
        models=[sha(folder/f'model{k}.json') for k in range(6)],cpu=1,gpu=0,api=0))
    h=[Retriever(folder/f'model{k}.json') for k in range(6)]
    folds=read(FOLD)
    replay=[]
    for i,(row,e) in enumerate(zip(inputs,expected,strict=True)):
        model=e['fold']
        if i<420:
            assert model>0 and i in folds['folds'][model-1]['held']
        else:
            assert model==0
        x=validate(row)
        x.update(content='do not read',gold=[199],prediction='fake',teacher='fake',sample_id='anonymous')
        actual=h[model].predict(x)
        actual.pop('id')
        assert actual=={k:v for k,v in e.items() if k not in {'id','i','fold'}},i
        replay.append(dict(i=i+1,id=e['id'],fold=model,**actual))
        if i%50==0:print(i,flush=True)
    lines(out/'replayed.jsonl',replay)
    assert replay==expected
    return dict(ok=True,train=420,dev=140,model_fields_replayed=560,anonymous_and_poisoned=True,
        output=sha(out/'replayed.jsonl'),no_live_gold=True)

if __name__=='__main__':
    out=ROOT/sys.argv[2]
    out.mkdir(parents=True,exist_ok=False)
    with (out/'run.log').open('x',encoding='utf8') as log,redirect_stdout(log),threadpool_limits(1):
        try:
            dump(out/'status.json',verify(ROOT/sys.argv[1],out))
        except BaseException:
            traceback.print_exc(file=log)
            dump(out/'status.json',dict(ok=False))
            raise
