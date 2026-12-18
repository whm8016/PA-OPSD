"""Same generated prefix at each weight, then read free responses separately."""
import torch,sys
import engine as e
from task import Path,read,rows,digest,write,add

@torch.no_grad()
def run():
    m=read(e.D/'manifest.json')
    assert m['stage']==sys.argv[1] and m['parent']==e.WEIGHT and m['seed']==1216
    assert m['steps']==m['api']==m['lr']==0 and m['limit']==192 and m['batch']==12
    assert digest(__file__)==m['code']['worker.py'] and m['plan']==digest('plan.md')
    assert all(digest(e.D/f)==h for f,h in m['files'].items())
    e.load()
    data=rows(e.D/'pool.jsonl');ix=rows(e.D/'indices.jsonl')
    assert len(data)==31 and len(ix)==60
    assert all(x['prompt']==e.op.ids(e.tok,x['public']) for x in data)
    ps={x['i']:x['prompt'] for x in data}
    prompts=[ps[v['i']]+v['prefix'] for v in ix]
    replay=rows(e.D/'replay.jsonl')
    for name,z in dict(parent={'path':str(e.START),'sha':e.WEIGHT},**m['versions']).items():
        p=Path(z['path']);assert digest(p/e.W)==z['sha']
        if name!='parent':e.restore(p)
        assert not e.net.training and not torch.is_grad_enabled()
        if name in ('parent','live2'):
            ys=e.infer(replay,'replay_'+name,192,12)
            assert [x[name] for x in replay]==[y['tokens'] for y in ys]
        for start in range(0,len(ix),6):
            x,mask=e.pack(prompts[start:start+6])
            pos=mask.cumsum(-1)-1;pos.masked_fill_(mask==0,1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=e.net(input_ids=x,attention_mask=mask,position_ids=pos,use_cache=False,logits_to_keep=1).logits
            assert logits.shape[1]==1 and torch.isfinite(logits).all()
            scores=logits[:,0,:].float()
            for v,r in zip(ix[start:start+6],scores,strict=True):
                best=int(r.argmax());token=v['token']
                add(e.O/'trace.jsonl',dict(model=name,location=v['name'],i=v['i'],token=token,
                    best=best,p=float(r.softmax(0)[token]),gap=float(r[best]-r[token])))
        if name.endswith('2'):e.infer(data,name,192,12)
        e.audit(p,True);assert digest(p/e.W)==z['sha'] and all(t.grad is None for t in e.net.parameters())
        print('PASS',name,flush=True)
    write(e.O/'done.json',dict(sha={p.name:digest(p) for p in e.O.glob('*.json*')},entry=digest(__file__),
        peak=torch.cuda.max_memory_allocated(),steps=0,api=0,batches=[12,12,7],penalty=e.net.generation_config.repetition_penalty,versions=m['versions']))
if __name__=='__main__':run()
