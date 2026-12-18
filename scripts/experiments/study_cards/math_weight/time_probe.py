"""No weight update. Original question and timestamp interventions."""
import torch,sys
import engine as e
from task import read,write,rows,add,digest

@torch.no_grad()
def run():
    e.load()
    m=read(e.D/'manifest.json')
    assert m['lr']==0 and m['plan']==digest('plan.md')
    views={k:rows(e.D/(k+'.jsonl')) for k in m['views']}
    for k,group in views.items():
        assert len(group)==140
        for a,x in zip(views['original'],group,strict=True):
            assert a['id']==x['id'] and x['prompt']==e.op.ids(e.tok,x['public'])
    prefix=[30709,101181,3837]
    just,past=105189,101056
    assert e.tok.encode('小同学，刚才',add_special_tokens=False)==prefix+[just]
    assert e.tok.encode('小同学，之前',add_special_tokens=False)==prefix+[past]
    def measure(group,pilot=False):
        p=[x['prompt']+prefix for x in group]
        ids,mask=e.pack(p)
        pos=(mask.cumsum(-1)-1).masked_fill(mask==0,1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=e.net(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False,logits_to_keep=1).logits[:,-1].float()
            if pilot:
                # Independent next-word check on the same input, asking for four positions.
                alt=e.net(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False,logits_to_keep=4).logits[:,-1].float()
                assert (z-alt).abs().max()<1
        prob=z.softmax(1)
        assert torch.isfinite(z).all() and torch.allclose(prob.sum(1),torch.ones(len(group),device='cuda'))
        return [dict(id=x['id'],j=x['j'],q=x['q'],n=len(p[i]),argmax=z[i].argmax().item(),
            just=z[i,just].item(),past=z[i,past].item(),prob=prob[i,just].item(),p_past=prob[i,past].item(),
            gap=(z[i,just]-z[i,past]).item(),logsum=z[i].logsumexp(-1).item()) for i,x in enumerate(group)]
    paths=dict(uniform=e.START,sft420=e.Path('../../warm420_bupt_20261215_r1/sft420/adapter'))
    for name,f in paths.items():
        assert digest(f/e.W)==m['models'][name]['sha'] and digest(f/'adapter_config.json')==m['models'][name]['cfg']
    for name,f in paths.items():
        e.restore(f)
        versions=[(p,p._version) for p in e.net.parameters()]
        assert not e.net.training
        first={k:measure(v[:4],True) for k,v in views.items()}
        write(e.O/(name+'_pilot.json'),first)
        short={k:e.infer(views[k][:4],name+'_pilot_'+k,limit=16,bs=4) for k in ('original','delay')}
        for k,group in views.items():
            for j in range(0,len(group),4):
                batch=measure(group[j:j+4])
                if j==0:assert batch==first[k]
                for b in batch:add(e.O/(name+'_'+k+'.jsonl'),b)
            print(name,k,'measured',flush=True)
        for k in short:
            obs=e.infer(views[k],name+'_free_'+k,limit=16,bs=4)
            assert short[k]==obs[:4]
        assert all(t.grad is None and t._version==v for t,v in versions)
        e.audit(f,True)
    write(e.O/'done.json',dict(api=0,updates=0,entry=digest(__file__),peak=torch.cuda.max_memory_allocated(),
        inputs=digest(e.D/'manifest.json'),hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':
    assert __debug__
    run()
