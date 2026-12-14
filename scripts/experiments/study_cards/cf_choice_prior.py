"""Re-use frozen R2 adapters on the new 120-user dual-history challenge."""
import sys
from pathlib import Path
from cf_choice import DEV,init,data,b,ROOT,public,ids,evaluate
def run(folder):
    parent=Path('../cf_policy_20261214_r2')
    target=Path(folder)
    target.mkdir()
    m,tok,rev=init()
    source=Path('evaluation.json')
    assert data.digest(source)==DEV
    sysmsg=b.packet_rows(ROOT/'packet','train')[0]['public'][0]
    test=[]
    for x in data.read_json(source):
        chat=public(x,sysmsg)
        test.append(dict(id=x['id'],chat=chat,p=ids(tok,chat)))
    assert len(test)==240
    for arm in ('signed_42','signed_314','sft_42'):
        d=parent/arm
        sha=data.digest(d/'adapter/adapter_model.safetensors')
        assert sha==data.read_json(d/'receipt.json')['sha']
        m.load_adapter(d/'adapter',adapter_name=arm)
        m.set_adapter(arm)
        m.eval()
        out=target/arm
        out.mkdir()
        data.write_json(out/'config.json',dict(base=rev,dev=DEV,sha=sha,source=data.digest(Path(__file__)),entry=data.digest(Path('cf_choice.py'))))
        if arm=='signed_42':evaluate(test[:16],out/'pilot.jsonl',tok,m)
        evaluate(test,out/'readout.jsonl',tok,m)
        if arm=='signed_42':
            assert list(data.read_jsonl(out/'pilot.jsonl'))==list(data.read_jsonl(out/'readout.jsonl'))[:16]
if __name__=='__main__':run(sys.argv[1])
