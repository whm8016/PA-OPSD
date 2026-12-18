"""Frozen readout. Only the user prompt suffix varies across the four rows."""
import torch
import engine as e
from task import read,rows,write,digest,split,H
@torch.no_grad()
def main():
    e.load()
    m=read(e.D/'manifest.json')
    assert m['lr']==0 and m['plan']==digest('plan.md') and m['seed']==e.SEED
    items=rows(e.D/'data.jsonl')
    assert len(items)==408
    for i in range(0,len(items),4):
        four=items[i:i+4]
        assert len({z['id'] for z in four})==1 and len({split(z)[2] for z in four})==4
        for x in four:
            assert x['prompt']==e.op.ids(e.tok,x['public']) and len(x['prompt'])+16<=32768
            assert not split(x)[1][H] and split(x)[:2]==split(four[0])[:2]
    w=e.Path('../fit01/result/paired')
    assert digest(w/e.W)==m['weight'] and digest(w/'adapter_config.json')==m['cfg']
    e.restore(w)
    assert not e.net.training
    before=[(p,p._version) for p in e.net.parameters()]
    pilot=e.infer(items[:16],'pilot',limit=16,bs=8)
    for r,x in zip(pilot,items[:16],strict=True):
        assert r['id']==x['id'] and x['prompt']==r['prompt'] and 0<len(r['tokens'])<=16
    print('pilot passed',flush=True)
    obs=e.infer(items,'formal',limit=16,bs=8)
    assert obs[:16]==pilot
    assert all(p.grad is None and p._version==v for p,v in before)
    e.audit(w,True)
    write(e.O/'done.json',dict(api=0,updates=0,weight=digest(w/e.W),entry=digest(__file__),peak=torch.cuda.max_memory_allocated(),
        inputs=digest(e.D/'manifest.json'),hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':main()
