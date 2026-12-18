import engine as e
from task import Path,read,rows,digest,write,add
import torch,sys
@torch.no_grad()
def run():
    m=read(e.D/'manifest.json')
    assert __debug__ and m['parent']==e.WEIGHT and m['stage']==sys.argv[1] and m['seed']==1216
    assert digest('plan.md')==m['plan'] and digest(__file__)==m['code']['worker.py']
    assert m['steps']==m['api']==0 and m['batch']==12 and m['limit']==192
    assert all(digest(e.D/f)==v for f,v in m['files'].items())
    e.load()
    data={k:rows(e.D/(k+'.jsonl')) for k in m['arms']}
    for ts in data.values():
        assert len(ts)==24
        for t,x in zip(ts,data['plain'],strict=True):
            assert t['id']==x['id'] and t['public'][1:]==x['public'][1:]
            assert e.op.ids(e.tok,t['public'])==t['prompt']
    replay=rows(e.D/'replay.jsonl')
    for name,h in m['versions'].items():
        p=Path('../../tutor_order_20261217_r1/fit05/result')/name
        assert digest(p/e.W)==h
        e.restore(p);assert not e.net.training and not torch.is_grad_enabled()
        rs=e.infer(replay,'replay_'+name,192,16)
        assert [x['tokens'] for x in rs]==rows(e.D/('expected_'+name+'.jsonl'))
        print('REPLAY_OK',name,flush=True)
        keys=m['arms'] if name=='live3' else ['plain']
        for k in keys:
            full=name+'_'+k
            if k in m['disabled']:
                assert data[k]==data['principle']
                for x in rows(e.O/'live3_principle.jsonl'):add(e.O/(full+'.jsonl'),x)
            else:e.infer(data[k],full,192,12)
        e.audit(p,True);assert all(t.grad is None for t in e.net.parameters()) and digest(p/e.W)==h
    write(e.O/'done.json',dict(sha={p.name:digest(p) for p in e.O.glob('*.json*')},entry=digest(__file__),
        peak=torch.cuda.max_memory_allocated(),steps=0,api=0,batch=12,limit=192,penalty=e.net.generation_config.repetition_penalty,versions=m['versions']))
if __name__=='__main__':run()
