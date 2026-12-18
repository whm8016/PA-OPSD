import engine as e
from task import read,write,rows,digest,Path
import sys,torch
@torch.no_grad()
def run():
    d=e.D;m=read(d/'manifest.json')
    assert __debug__ and sys.argv[1]==m['stage'] and digest('plan.md')==m['plan']
    assert m['steps']==m['api']==0 and m['seed']==1216 and m['code']['worker.py']==digest(__file__)
    paths=dict(parent=e.START,live=Path('../../tutor_admit_20261217_r1/cycle03/result/live'))
    assert all(digest(p/'adapter_model.safetensors')==m[k] for k,p in paths.items())
    assert all(digest(d/f)==h for f,h in m['files'].items())
    e.load();e.restore(e.START)
    tests=rows(d/'replay.jsonl')
    ys=e.infer(tests,'replay',192,12)
    assert len(tests)==12 and all(x['expected']==y['tokens'] for x,y in zip(tests,ys,strict=True))
    print('REPLAY_OK',flush=True)
    data={k:rows(d/(k+'.jsonl')) for k in m['arms']}
    for ts in data.values():
        assert len(ts)==30
        for t,x in zip(ts,data['plain'],strict=True):
            assert t['id']==x['id'] and t['public'][1:]==x['public'][1:] and e.op.ids(e.tok,t['public'])==t['prompt']
    for net,p in paths.items():
        e.restore(p);assert not e.net.training and not torch.is_grad_enabled()
        for j in range(0,30,10):
            for k,ts in data.items():
                e.infer(ts[j:j+10],net+'_'+k,192,10)
            print('FINISHED',net,j+10,flush=True)
        e.audit(p,True)
        assert all(t.grad is None for t in e.net.parameters())
    write(e.O/'done.json',dict(sha={p.name:digest(p) for p in e.O.glob('*.json*')},entry=digest(__file__),
        peak=torch.cuda.max_memory_allocated(),steps=0,api=0,batch=10,limit=192,penalty=e.net.generation_config.repetition_penalty,
        versions={k:digest(p/'adapter_model.safetensors') for k,p in paths.items()}))
if __name__=='__main__':run()
