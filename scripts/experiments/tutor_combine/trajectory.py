"""Replay the three existing snapshots on the full ordinary-input panel."""
import engine as e
from task import read,write,rows,digest,Path
import sys,torch
@torch.no_grad()
def run():
    d=e.D;m=read(d/'manifest.json')
    assert __debug__ and sys.argv[1]==m['stage'] and digest('plan.md')==m['plan']
    assert m['steps']==m['api']==0 and m['seed']==1216 and m['code']['worker.py']==digest(__file__)
    assert m['batch']==16 and m['limit']==192 and list(m['versions'])==['live1','live2','fixed2']
    paths={k:Path('../../tutor_admit_20261217_r1/cycle0'+k[-1]+'/result')/k[:-1] for k in m['versions']}
    assert all(digest(p/'adapter_model.safetensors')==m['versions'][k] for k,p in paths.items())
    assert all(digest(d/f)==h for f,h in m['files'].items())
    e.load()
    ts=rows(d/'dev.jsonl')
    assert len(ts)==140 and all(e.op.ids(e.tok,t['public'])==t['prompt'] for t in ts)
    expected=read(d/'expected.json')
    for k,p in paths.items():
        e.restore(p);assert not e.net.training and not torch.is_grad_enabled()
        ys=e.infer(ts[:16],k,192,16)
        assert [v['tokens'] for v in ys]==expected[k]
        print('REPLAY_OK',k,flush=True)
        e.infer(ts[16:],k,192,16)
        e.audit(p,True)
        assert all(t.grad is None for t in e.net.parameters())
    write(e.O/'done.json',dict(sha={p.name:digest(p) for p in e.O.glob('*.json*')},entry=digest(__file__),
        peak=torch.cuda.max_memory_allocated(),steps=0,api=0,batch=16,limit=192,penalty=e.net.generation_config.repetition_penalty,
        versions={k:digest(p/'adapter_model.safetensors') for k,p in paths.items()}))
if __name__=='__main__':run()
