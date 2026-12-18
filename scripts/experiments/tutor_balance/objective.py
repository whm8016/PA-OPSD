"""Contrast only the suffix after the last shared generated token."""
def suffix(t,field):
    y=t[field]
    k=t['prefix']
    assert 0<=k<min(len(t['chosen']),len(t['rejected']))
    assert t['chosen'][:k]==t['rejected'][:k] and t['chosen'][k]!=t['rejected'][k]
    inputs=t['prompt']+y[:-1]
    cut=len(t['prompt'])+k-1
    assert 0<=cut and inputs[cut+1:]==y[k:-1]
    assert len(inputs)-cut==len(y[k:])
    return inputs,cut,y[k:]

def check_batch(data):
    fit=[next(t for t in data if t['kind']==kind) for kind in 'HM']
    hold=[next(t for t in data if t['kind']==kind and t['q'] not in {u['q'] for u in fit}) for kind in 'HM']
    assert len({t['id'].split('||')[0] for t in fit+hold})==4
    return fit,hold

def preference(margin,ref):
    import math
    x=10*(margin-ref)
    return max(-x,0)+math.log1p(math.exp(-abs(x))),-10/(1+math.exp(min(x,500)))

def head_logp(head,h,y,grad,chunk=20):
    """All-vocabulary log softmax. Chunked derivative wrt hidden states of a frozen head."""
    import torch
    assert not head.weight.requires_grad and len(h)==len(y)
    values=[];deriv=[]
    for a in range(0,len(y),chunk):
        u=h[a:a+chunk].detach().requires_grad_(grad)
        v=head(u).float()
        labels=torch.tensor(y[a:a+chunk],device=u.device)
        logp=-torch.nn.functional.cross_entropy(v,labels,reduction='none')
        if grad:
            deriv.append(torch.autograd.grad(logp.sum()/len(y),u)[0])
        values.append(logp.detach())
        del v,u,logp
    return torch.cat(values),torch.cat(deriv) if grad else None
