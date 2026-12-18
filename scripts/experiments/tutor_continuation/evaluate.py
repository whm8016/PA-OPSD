"""Deployment only. No graded references, feedback or forced prefix."""
import sys,torch
from pathlib import Path
import engine as e
from task import rows,read,write,digest
def run(stage):
    m=read(e.D/'manifest.json')
    assert __debug__ and stage==m['stage']
    base=Path('../../tutor_transfer_20261216_r1/phase03/result/live')
    e.START=base;e.WEIGHT=m['parent'];e.CONFIG=m['config']
    e.load()
    people=rows(e.D/'dev.jsonl')
    assert len(people)==62 and all(t['prompt']==e.op.ids(e.tok,t['public']) for t in people)
    used={};seen={}
    for tag,h in m['models'].items():
        path=base if tag=='parent' else Path('..')/('cycle03' if tag=='live' else 'static01')/'result'/tag
        assert digest(path/e.W)==h
        if h not in seen:
            e.restore(base)
            if tag!='parent':
                e.peft.set_peft_model_state_dict(e.net,e.warm.weights(path),adapter_name='default')
                e.audit(base)
            loaded=e.warm.weights(path)
            for n,p in e.net.named_parameters():
                if p.requires_grad:assert torch.equal(p.detach().cpu(),loaded.pop(n.replace('.default.','.')))
            assert not loaded
            e.infer(people,tag,limit=192,bs=16)
            seen[h]=tag
        used[tag]=seen[h]
    write(e.O/'done.json',dict(entry=digest(__file__),models=m['models'],used=used,hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':run(sys.argv[1])
