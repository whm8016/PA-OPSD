"""Evaluate changed-condition versions without exposing any labels to the model."""
from pathlib import Path
import sys,torch
from cf_choice import init,ids,data,evaluate
from cf_math_clean import public
PARENT=Path('../cf_math_20261214_r5')
PIN='132cd0e753faa63c586e7f2e93887abce49838c15093e168ea1461f39e80756a'
def run(name,arms):
    out=Path(name);out.mkdir()
    assert data.digest(Path('counter.json'))==PIN
    m,tok,rev=init()
    test=[]
    for x in data.read_json(Path('counter.json')):
        c=public(x)
        test.append(dict(id=x['id'],chat=c,p=ids(tok,c)))
    assert len(test)==64
    cfg=dict(base=rev,pin=PIN,limit=48,batch=16,adapters={},src=data.digest(Path(__file__)),prompt=data.digest(PARENT/'cf_math_clean.py'))
    for a in arms:
        if a=='cleanBase':assert a==arms[0]
        else:
            d=PARENT/a
            h=data.digest(d/'adapter/adapter_model.safetensors')
            assert h==data.read_json(d/'receipt.json')['sha']
            m.load_adapter(d/'adapter',adapter_name=a)
            m.set_adapter(a)
            assert list(m.active_adapters)==[a]
            cfg['adapters'][a]=h
        print(a,flush=True)
        if a==arms[0]:evaluate(test[:16],out/'pilot.jsonl',tok,m)
        evaluate(test,out/(a+'.jsonl'),tok,m)
        if a==arms[0]:assert list(data.read_jsonl(out/'pilot.jsonl'))==list(data.read_jsonl(out/(a+'.jsonl')))[:16]
        data.write_json(out/'config.json',cfg)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
