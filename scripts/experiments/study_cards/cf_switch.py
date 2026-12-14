"""Frozen replay of the two-order, two-target XES intervention. No labels here."""
from pathlib import Path
import sys
from cf_choice import init,data,b,ROOT,public,ids,evaluate

R3=Path('../cf_choice_20261214_r3')
PIN='437f93dac2f8c9bc8e4b08fbb14a0df402613d003114f959cbbbb514702712ff'
def replay(name,arms):
    out=Path(name);out.mkdir()
    assert data.digest(Path('public.json'))==PIN
    m,tok,rev=init()
    msg=b.packet_rows(ROOT/'packet','train')[0]['public'][0]
    test=[]
    for x in data.read_json(Path('public.json')):
        chat=public(x,msg)
        test.append(dict(id=x['id'],chat=chat,p=ids(tok,chat)))
    assert len(test)==len(set(x['id'] for x in test))==308
    cfg=dict(base=rev,source=data.digest(Path(__file__)),pin=PIN,adapters={},limit=48,batch=16)
    for arm in arms:
        d=R3/arm
        h=data.digest(d/'adapter/adapter_model.safetensors')
        assert h==data.read_json(d/'receipt.json')['sha']
        cfg['adapters'][arm]=h
        m.load_adapter(d/'adapter',adapter_name=arm)
        m.set_adapter(arm)
        assert list(m.active_adapters)==[arm]
        print(arm,h,flush=True)
        if arm==arms[0]:
            evaluate(test[:16],out/'pilot.jsonl',tok,m)
            p=list(data.read_jsonl(out/'pilot.jsonl'))
            assert len(p)==16 and all(x['content'].strip() for x in p)
        evaluate(test,out/(arm+'.jsonl'),tok,m)
        if arm==arms[0]:assert list(data.read_jsonl(out/(arm+'.jsonl')))[:16]==p
        data.write_json(out/'config.json',cfg)
if __name__=='__main__':replay(sys.argv[1],sys.argv[2:])
