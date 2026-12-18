"""No prefixes, no updates. Keep four manipulations in separate, identical batches."""
import torch
import engine as e
from task import add,digest,write,rows,read,status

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
    def together(ids,label):
        data=[groups[k][i] for i in ids for k in m['views']]
        ans=e.infer(data,label+'mix',limit=16,bs=8)
        result={}
        for j,k in enumerate(m['views']):
            part=result[k]=ans[j::4]
            for r,i in zip(part,ids,strict=True):
                assert r['prompt']==groups[k][i]['prompt'] and r['id']==groups[k][i]['id']
                add(e.O/(label+k+'.jsonl'),r)
        for j,i in enumerate(ids):
            for d in '27':
                if groups['empty'+d][i]['prompt']==groups['visible'+d][i]['prompt']:
                    assert result['empty'+d][j]==result['visible'+d][j]
        return result
    controls=[i for i in range(140) if groups['empty2'][i]['prompt']==groups['visible2'][i]['prompt']]
    assert len(controls)==4
    for arm,path in models.items():
        info=m['models'][arm]
        assert info['sha']==digest(path/e.W) and info['cfg']==digest(path/'adapter_config.json')
        e.restore(path)
        assert not e.net.training
        before=[(p,p._version) for p in e.net.parameters()]
        together(controls,arm+'_control_')
        pilot=together(range(8),arm+'_pilot_')
        for k,obs in pilot.items():
            for r,x in zip(obs,groups[k][:8],strict=True):
                assert r['prompt']==x['prompt'] and 0<len(r['tokens'])<=16
                assert all(r[key]==val for key,val in status(x,r['content']).items())
        print(arm,'pilot passed',flush=True)
        result=together(range(140),arm+'_')
        for k,v in result.items():assert v[:8]==pilot[k]
        assert all(p.grad is None and p._version==v for p,v in before)
        e.audit(path,True)
        write(e.O/(arm+'_audit.json'),dict(updates=0,weight=digest(path/e.W)))
    write(e.O/'done.json',dict(api=0,updates=0,entry=digest(__file__),peak=torch.cuda.max_memory_allocated(),
        joint=digest('paired.md'),inputs=digest(e.D/'manifest.json'),hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':main()
