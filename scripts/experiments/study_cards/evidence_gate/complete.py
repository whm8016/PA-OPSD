"""Deployment readout, no teacher inputs, no fitting."""
import torch
import engine as e
from task import read,rows,write,digest,status
@torch.no_grad()
def main():
    e.load()
    m=read(e.D/'manifest.json')
    assert m['lr']==0 and m['plan']==digest('plan.md') and m['seed']==e.SEED
    data=rows(e.D/'dev.jsonl')
    assert len(data)==140
    for x in data:
        assert x['prompt']==e.op.ids(e.tok,x['public']) and len(x['prompt'])+192<=32768
    for arm,info in m['models'].items():
        f=e.Path('../fit01/result')/arm
        assert digest(f/e.W)==info['sha'] and digest(f/'adapter_config.json')==info['cfg']
        assert digest(f.parent/(arm+'_dev.jsonl'))==info['short']
        before=rows(f.parent/(arm+'_dev.jsonl'))
        e.restore(f)
        assert not e.net.training
        versions=[(p,p._version) for p in e.net.parameters()]
        pilot=e.infer(data[:4],arm+'_pilot',limit=192,bs=4)
        for x,z,r in zip(data[:4],before[:4],pilot,strict=True):
            assert x['prompt']==z['prompt']==r['prompt'] and z['id']==r['id']==x['id']
            assert r['tokens'][:16]==z['tokens'] and 0<len(r['tokens'])<=192
            assert all(r[k]==v for k,v in status(x,r['content']).items())
        print(arm,'pilot checked',flush=True)
        obs=e.infer(data,arm+'_dev',limit=192,bs=4)
        assert obs[:4]==pilot
        assert all(t.grad is None and t._version==v for t,v in versions)
        e.audit(f,True)
        write(e.O/(arm+'_check.json'),dict(weight=digest(f/e.W),updates=0,short_match=sum(a['tokens'][:16]==b['tokens'] for a,b in zip(obs,before,strict=True))))
    sample=rows(e.D/'sample.jsonl')
    assert m['batch']==16 and len(sample)==64
    from task import split,H
    for i,j in enumerate(m['indices']):
        x,y=sample[2*i:2*i+2]
        assert x==data[j] and x['id']==y['id'] and x['prediction']==y['prediction']
        assert split(x)[::2]==split(y)[::2] and split(x)[1][H] and not split(y)[1][H]
        assert e.op.ids(e.tok,y['public'])==y['prompt'] and len(y['prompt'])+192<=32768
    for arm,info in {**m['prior'],**m['models']}.items():
        f=e.START if arm=='uniform' else e.Path('../../time_binding_20261216_r1/fit01/result/fixed') if arm=='fixed' else e.Path('../fit01/result')/arm
        assert digest(f/e.W)==info['sha'] and digest(f/'adapter_config.json')==info['cfg']
        e.restore(f)
        assert not e.net.training
        versions=[(p,p._version) for p in e.net.parameters()]
        small=e.infer(sample[:8],arm+'_trial',limit=192,bs=8)
        for x,z in zip(sample[:8],small,strict=True):
            assert x['prompt']==z['prompt'] and x['id']==z['id'] and 0<len(z['tokens'])<=192
            assert all(z[k]==v for k,v in status(x,z['content']).items())
        obs=e.infer(sample,arm+'_sample',limit=192,bs=16)
        assert all(t.grad is None and t._version==v for t,v in versions)
        e.audit(f,True)
        write(e.O/(arm+'_sample_check.json'),dict(weight=digest(f/e.W),updates=0,same8=sum(x==z for x,z in zip(small,obs[:8],strict=True))))
    write(e.O/'done.json',dict(api=0,updates=0,entry=digest(__file__),peak=torch.cuda.max_memory_allocated(),
        inputs=digest(e.D/'manifest.json'),hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':
    assert __debug__
    main()
