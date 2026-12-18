"""Correction mean plus an optional mean over disjoint preservation examples."""
import torch
import torch.nn.functional as F
if __package__:
    from ..pivot_math.learn import objective
else:
    from pivot_loss import objective

def bounds(x):
    start=len(x['prompt'])+len(x['context'])-1
    assert start>=0 and x['tokens']
    return slice(start,start+len(x['tokens']))

def span_loss(z,x,keep_weight):
    """Pass only the causal logits for x['tokens']; four examples of each task per step."""
    assert z.ndim==2 and len(z)==len(x['tokens']) and keep_weight in (0,1)
    y=torch.as_tensor(x['tokens'],device=z.device,dtype=torch.long)
    if x['task']=='repair':
        assert x['bad']!=x['tokens'][0]
        return objective(z,y,0,x['bad'],True)/4
    assert x['task']=='keep' and 'bad' not in x
    return F.cross_entropy(z,y)*(keep_weight/4)
