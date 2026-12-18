"""Frozen 7B inference. Never supplies a reference draft or a diagnostic label."""
import torch,sys
from pathlib import Path
import engine as e
from task import digest,read,rows,write,facts

@torch.no_grad()
def run():
    e.load()
    m=read(e.D/'manifest.json')
    assert m['lr']==0 and m['seed']==e.SEED and m['plan']==digest('plan.md')
    smoke=sys.argv[1].startswith('smoke')
    dev=rows(e.D/'dev.jsonl')
    assert len(dev)==140 and all(e.op.ids(e.tok,x['public'])==x['prompt'] and facts(x)[0]==x['q'] for x in dev)
    tuned=Path('../../pivot_math_20261217_r1/fit01/result/binary')
    assert digest(tuned/'adapter_config.json')=='330e374da8ef3ec2388167f9d90385af31d9186a912c7c968c40eec187c919dd'
    for idx,(arm,path) in enumerate([('u',e.START),('t',tuned)]):
        assert m['weights'][idx]==digest(path/e.W)
        if idx:e.peft.set_peft_model_state_dict(e.net,e.warm.weights(path),adapter_name='default')
        e.net.eval()
        def frozen():
            e.audit(e.START,not idx)
            state=e.warm.weights(path)
            for name,z in e.net.named_parameters():
                assert z.grad is None
                if z.requires_grad:
                    assert '.default.' in name and torch.equal(z.cpu(),state.pop(name.replace('.default.','.')))
            assert not state
        frozen()
        if smoke:e.infer(dev[:4],arm+'4',limit=192,bs=4)
        e.infer(dev[:16] if smoke else dev,arm+'16',limit=192,bs=16)
        frozen()
    write(e.O/'done.json',dict(steps=0,api=0,weights=m['weights'],entry=digest(__file__),inputs=digest(e.D/'manifest.json'),
          hashes={x.name:digest(x) for x in e.O.glob('*.json*')}))
if __name__=='__main__':
    assert __debug__
    run()
