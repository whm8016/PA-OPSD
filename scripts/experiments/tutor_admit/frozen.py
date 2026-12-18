import engine as e
import torch,sys,contextlib
from task import read,write,rows,digest
@torch.no_grad()
def run():
    m=read(e.D/'manifest.json')
    assert __debug__ and m['stage']==sys.argv[1] and m['steps']==m['api']==0 and m['seed']==1216
    assert m['parent']==e.WEIGHT and digest('plan.md')==m['plan']
    for f,h in m['files'].items():assert digest(e.D/f)==h
    for f,h in m['code'].items():assert digest(f)==h
    e.load();e.restore(e.START)
    replay=rows(e.D/'replay.jsonl')
    assert len(replay)==12 and all(e.op.ids(e.tok,t['public'])==t['prompt'] for t in replay)
    out=e.infer(replay,'replay',192,12)
    assert all(t['expected']==x['tokens'] for t,x in zip(replay,out,strict=True))
    data={k:rows(e.D/(k+'.jsonl')) for k in m['arms']}
    for name,ts in data.items():
        assert len(ts)==24
        for t,v in zip(ts,data['plain'],strict=True):
            assert t['id']==v['id'] and e.op.ids(e.tok,t['public'])==t['prompt']
    modes={}
    for key in ['live','base']:
        with (e.net.disable_adapter() if key=='base' else contextlib.nullcontext()):
            flags=[m.disable_adapters for m in e.net.modules() if hasattr(m,'lora_A') and 'default' in m.lora_A]
            assert len(flags)==196 and all(v==(key=='base') for v in flags)
            modes[key]=sum(flags)
            for name,ts in data.items():e.infer(ts,key+'_'+name,192,12)
    assert all(p.grad is None for p in e.net.parameters())
    e.audit(e.START,True)
    write(e.O/'done.json',dict(entry=digest(__file__),steps=0,api=0,disabled=modes,hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':run()
