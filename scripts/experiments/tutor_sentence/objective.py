"""Supervise the complete correction, reweight the semantic roles missed on a real rollout."""
def focus(code):
    assert code in ('O','O+') or code and set(code)<=set('HAMDUX?')
    return (bool(set(code)&set('HAX')),code=='O',bool(set(code)&set('MDU')))
def plan(t,code):
    y=t['target'];r=t['role'];header=t['prompt']+t['opening']
    assert len(r)==len(y) and set(r)=={0,1,2} and y[-1]==151645 and r==sorted(r)
    factors=focus(code)
    w=[4 if factors[k] else 1 for k in r]
    labels=[-100]*len(header)+y
    ids=header+y[:-1];cut=len(header)-1
    assert ids[cut+1:]==y[:-1] and labels[1:][cut:]==y and set(labels[1:][:cut])=={-100}
    return ids,cut,y,[v/sum(w) for v in w]
def loss(net,t,code,scale,tag):
    import torch
    import torch.nn.functional as F
    ids,cut,y,w=plan(t,code)
    grad=scale>0
    assert not net.head.weight.requires_grad
    with torch.set_grad_enabled(grad),torch.autocast('cuda',dtype=torch.bfloat16):
        h=net.model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False,return_dict=True).last_hidden_state[0,cut:]
        assert len(h)==len(y)
        grads=[];cost=[];direct=[]
        for a in range(0,len(y),16):
            u=h[a:a+16].detach().requires_grad_(grad)
            logits=net.head(u).float()
            labels=torch.tensor(y[a:a+16],device=u.device)
            weights=torch.tensor(w[a:a+16],dtype=torch.float32,device=u.device)
            ce=F.cross_entropy(logits,labels,reduction='none')
            value=(ce*weights).sum()
            cost.append(value.detach())
            if grad:
                dl,du=torch.autograd.grad(value*scale,(logits,u))
                expected=(logits.detach().softmax(-1).gather(1,labels[:,None]).flatten()-1)*weights*scale
                observed=dl.gather(1,labels[:,None]).flatten()
                assert torch.allclose(observed,expected,atol=2e-8,rtol=2e-5)
                direct.append(observed)
                grads.append(du)
            del logits,u,value,ce
        value=float(torch.stack(cost).sum())
    if grad:
        delta=torch.cat(grads)
        assert torch.isfinite(delta).all()
        h.backward(delta)
        scores=torch.cat(direct).tolist()
        masses=[sum(v for v,k in zip(w,t['role']) if k==r) for r in range(3)]
        norms=[sum(abs(v) for v,k in zip(scores,t['role']) if k==r) for r in range(3)]
        assert min(norms)>0
        from ..tutor_repair.task import add
        add(net.o/'tokens.jsonl',dict(tag=tag,i=t['i'],code=code,scale=scale,cut=cut,labels=y,role=t['role'],w=w,mass=masses,logit_grad=scores,l1=norms,loss=value))
    return value
