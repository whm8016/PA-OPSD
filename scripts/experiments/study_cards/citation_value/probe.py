"""No prefixes, no updates. Keep four manipulations in separate, identical batches."""
import torch
import engine as e
from task import digest,write,rows,read,status

@torch.no_grad()
def main():
    e.load()
    m=read(e.D/'manifest.json')
    assert m['seed']==e.SEED and m['lr']==0 and m['plan']==digest('plan.md')
    assert not (e.D/'mapping.jsonl').exists()
    groups={k:rows(e.D/(k+'.jsonl')) for k in m['views']}
    for k,data in groups.items():
        assert len(data)==140
        for x,y in zip(data,groups['visible2'],strict=True):
            assert x['prompt']==e.op.ids(e.tok,x['public']) and x['id']==y['id']
            assert x['prediction']==y['prediction'] and len(x['prompt'])+16<=32768
    models={'uniform':e.START,'fixed':e.Path('../../time_binding_20261216_r1/fit01/result/fixed')}
    for arm,path in models.items():
        info=m['models'][arm]
        assert info['sha']==digest(path/e.W) and info['cfg']==digest(path/'adapter_config.json')
        e.restore(path)
        assert not e.net.training
        before=[(p,p._version) for p in e.net.parameters()]
        pilot={k:e.infer(v[:8],arm+'_pilot_'+k,limit=16,bs=8) for k,v in groups.items()}
        for k,obs in pilot.items():
            for r,x in zip(obs,groups[k][:8],strict=True):
                assert r['prompt']==x['prompt'] and 0<len(r['tokens'])<=16
                assert all(r[key]==val for key,val in status(x,r['content']).items())
        print(arm,'pilot passed',flush=True)
        for k,v in groups.items():
            obs=e.infer(v,arm+'_'+k,limit=16,bs=8)
            assert obs[:8]==pilot[k]
        assert all(p.grad is None and p._version==v for p,v in before)
        e.audit(path,True)
        write(e.O/(arm+'_audit.json'),dict(updates=0,weight=digest(path/e.W)))
    write(e.O/'done.json',dict(api=0,updates=0,entry=digest(__file__),peak=torch.cuda.max_memory_allocated(),
        inputs=digest(e.D/'manifest.json'),hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':main()
