"""One real update. No new layer, no privileged model, no response processing."""
import sys,math
import torch
import torch.nn.functional as F
import itertools,numpy as np

def project(delta,guards):
    # min ||x-d||^2 /2 subject to U x <= 0, U rows normalized.
    U=torch.stack([v/v.norm() for v in guards])
    assert torch.isfinite(U).all() and len(U)<=8
    K=(U@U.T).cpu().double().numpy()
    b=(U@delta).cpu().double().numpy()
    best=None
    for count in range(len(b)+1):
        for active in itertools.combinations(range(len(b)),count):
            idx=list(active)
            lm=np.zeros_like(b)
            if idx:
                lm[idx]=np.linalg.lstsq(K[np.ix_(idx,idx)],b[idx],rcond=1e-7)[0]
            rem=b-K@lm
            if min(lm)<-1e-8 or max(rem)>1e-8 or abs(lm@rem)>1e-9:continue
            norm=float(lm@K@lm)
            if best is None or best[0]>norm:best=(norm,lm)
    assert best is not None
    shifted=delta-U.T@torch.tensor(best[1],device=delta.device,dtype=delta.dtype)
    assert float((U@shifted).max())<=max(1e-8,float(delta.norm())*1e-5)
    return shifted,dict(gram=K.tolist(),direction=b.tolist(),multipliers=best[1].tolist())

def masked_ce(logits,labels,mask):
    assert len(logits)==len(labels)==len(mask) and mask.any() and mask.dtype==torch.bool
    ce=F.cross_entropy(logits,labels,reduction='none')
    return ce[mask].mean()

def execute():
    import engine as e
    from task import read,rows,write,digest,add
    e.load()
    m=read(e.D/'manifest.json')
    data=rows(e.D/'train.jsonl');xs=rows(e.D/'feedback.jsonl')
    assert m['capture_sha']==digest('../capture01/result/before_train.jsonl')
    originals=rows('../capture01/result/before_train.jsonl')
    tags=[]
    for x in xs:
        a=next(z for z in data if z['id']==x['id'])
        r=next(z for z in originals if z['id']==x['id'])
        assert r['content']==x['original'] and r['prompt']==x['prompt']==e.op.ids(e.tok,a['public'])
        assert e.tok.decode(x['new'],skip_special_tokens=False)==x['corrected']
        assert x['old']==r['tokens'][:len(x['old'])]
        old,new=x['old'],x['new']
        assert old[x['old_start']:]==new[x['new_start']:] and new[x['new_start']:]
        tags.append((x,'repair',new,x['start'],x['new_start']))
    for x in xs:
        for key in ['old','new']:
            tags.append((x,key,x[key],x[key+'_start'],len(x[key])))
    net=e.net;net.train()
    trainable=[(n,p) for n,p in net.named_parameters() if p.requires_grad]
    assert len(trainable)==392 and all('.lora_' in n and '.default.' in n and p.dtype==torch.float32 for n,p in trainable)
    pars=[p for n,p in trainable]
    frozen=[(p,p._version) for p in net.parameters() if not p.requires_grad]
    def cat(values):return torch.cat([a.detach().reshape(-1) for a in values])
    def put(vector):
        with torch.no_grad():
            start=0
            for p in pars:
                p.copy_(vector[start:start+p.numel()].view_as(p));start+=p.numel()
            assert start==len(vector)
    def loss(t,check=False):
        x,role,ids,a,b=t
        prompt=x['prompt']
        assert 0<=a<b<=len(ids)
        z=e.op.logits(net,prompt,ids).float()
        y=torch.tensor(ids,device=z.device)
        mask=torch.zeros_like(y,dtype=torch.bool);mask[a:b]=True
        l=masked_ce(z,y,mask)
        if check:
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                # Cross-check positions against an independent full forward of the prompt and complete reply.
                seq=torch.tensor([prompt+ids],device=z.device)
                alt=net(input_ids=seq,logits_to_keep=len(ids)+1,use_cache=False).logits[0,:-1].float()
                mismatch=(alt-z).abs().max().item()
                assert mismatch<2.5,mismatch
            z.retain_grad()
            l.backward()
            assert all(p.grad is None and p._version==version for p,version in frozen)
            with torch.no_grad():
                expected=z.softmax(-1);expected.scatter_add_(1,y[:,None],-torch.ones_like(y[:,None],dtype=z.dtype))
                expected*=mask[:,None]/mask.sum()
                gap=(expected-z.grad).abs().max().item()
                assert gap<2e-6 and not z.grad[~mask].count_nonzero() and z.grad[mask].norm()>0
                add(e.O/'position.jsonl',dict(i=x['i'],role=role,start=a,stop=b,targets=ids[a:b],ce=l.item(),grad=z.grad.norm(dim=1).tolist(),error=gap,shift_delta=mismatch))
        return l.item()
    grads=[];before=[]
    for t in tags:
        net.zero_grad(set_to_none=True)
        before.append(loss(t,True))
        grads.append(cat(p.grad for p in pars))
        assert grads[-1].norm()>0 and torch.isfinite(grads[-1]).all()
    n=len(xs)
    repair=torch.stack(grads[:n]).mean(0);guards=grads[n:]
    base=cat(pars)
    opt=torch.optim.AdamW(pars,lr=m['lr'],weight_decay=0.)
    start=0
    for p in pars:
        p.grad=repair[start:start+p.numel()].view_as(p).clone()
        start+=p.numel()
    clipped=torch.nn.utils.clip_grad_norm_(pars,1.)
    opt.step();opt.zero_grad(set_to_none=True)
    delta=cat(pars)-base
    put(base)
    step,dual=project(delta,guards)
    assert repair@step<0
    put(base+step)
    actual=cat(pars)-base
    assert torch.isfinite(actual).all() and float(actual.norm())>0 and repair@actual<0
    assert all(int(opt.state[p]['step'])==1 for p in pars)
    assert all(p.grad is None and p._version==version for p,version in frozen)
    net.eval()
    changes=e.audit(e.START)
    folder=e.O/'updated'
    net.save_pretrained(folder,selected_adapters=['default'])
    with torch.no_grad():
        after=[loss(t) for t in tags]
    receipt=dict(base=e.WEIGHT,sha=digest(folder/e.W),actual_steps=1,lr=m['lr'],size=len(xs),tensors=len(pars),matrices=len(changes),
        optimized=base.numel(),grad_norm=clipped.item(),proposal=delta.norm().item(),step=actual.norm().item(),
        projected_delta=(actual-delta).norm().item(),effective_l2=math.sqrt(sum(c*c for c in changes)),snapshot_equal=True,
        before=before,after=after,dual=dual,parameters=[k for k,p in trainable],
        inner_products=[[float(g@d) for g in [repair]+guards] for d in [delta,step,actual]],entry=digest(__file__))
    write(e.O/'update.json',receipt)
    print('UPDATE',before,after,receipt['step'],flush=True)
    e.restore(folder)
    assert torch.equal(cat(pars),base+actual)
    with torch.no_grad():
        reloaded=[loss(t) for t in tags]
    assert np.allclose(after,reloaded,rtol=0,atol=1e-6)
    for split in ['train','dev']:
        items=rows(e.D/(split+'.jsonl'))
        assert all(t['prompt']==e.op.ids(e.tok,t['public']) for t in items)
        e.infer(items,'after_'+split,limit=192,bs=4)
    write(e.O/'done.json',dict(reloaded=reloaded,peak=torch.cuda.max_memory_allocated(),hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':
    assert __debug__
    execute()
