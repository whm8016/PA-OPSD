"""Run full, unedited answers from a frozen 7B teacher."""
import engine as e
from task import read,rows,write,digest
import sys,torch
@torch.no_grad()
def run():
    m=read(e.D/'manifest.json')
    assert m['stage']==sys.argv[1] and digest(__file__)==m['code']['worker.py'] and m['plan']==digest('plan.md')
    assert m['parent']==e.WEIGHT and m['lr']==m['api']==m['steps']==0 and m['bs']==8 and m['limit']==192
    assert all(digest(e.D/f)==h for f,h in m['files'].items())
    e.load();assert not e.net.training and not torch.is_grad_enabled()
    replay=rows(e.D/'replay.jsonl')
    ref=e.infer(replay,'replay',192,m['replay_bs'])
    assert [x['tokens'] for x in ref]==[t['expected'] for t in replay]
    print('REPLAY_OK',len(ref),flush=True)
    for k in m['arms']:
        ts=rows(e.D/(k+'.jsonl'))
        assert all(t['prompt']==e.op.ids(e.tok,t['public']) for t in ts)
        e.infer(ts,k,192,8)
    e.audit(e.START,True)
    assert all(p.grad is None for p in e.net.parameters()) and digest(e.START/e.W)==e.WEIGHT
    write(e.O/'done.json',dict(sha={f.name:digest(f) for f in e.O.glob('*.json*')},entry=digest(__file__),steps=0,api=0,bs=8,
        penalty=e.net.generation_config.repetition_penalty,peak=torch.cuda.max_memory_allocated()))
if __name__=='__main__':run()
