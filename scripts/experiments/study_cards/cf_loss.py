"""One sampled response, per-response normalization, only student receives gradients."""
import torch
from torch.nn import functional as F

def objective(x,good,bad,a,b,cf=True,check=None):
    assert a!=b and x.shape==good.shape==bad.shape
    with torch.no_grad():
        p=good.float().log_softmax(-1)
        q=bad.float().log_softmax(-1)
        # Total variation is bounded; require a signed effect on the audited edit.
        tv=(p.exp()-q.exp()).abs().sum(-1)*.5
        margin=p[:,a]-p[:,b]
        effect=margin-(q[:,a]-q[:,b])
        direct=(margin>0)&(effect>.693147)&(p[:,a]>-4.60517)&(p[:,a]>q[:,a])
        if check is not None:
            # Require sensitivity at the verified reference edit. Only sampled
            # prefixes receive gradients. Variation elsewhere is a proxy.
            verified=(check[0]>0)&(check[0]-check[1]>.693147)
            keep=(tv>.025)&verified
        else:
            keep=direct
        w=1+24*keep*tv if cf else torch.ones_like(tv)
    kl=(p.exp()*(p-x.float().log_softmax(-1))).sum(-1)
    return (kl*w).sum()/w.sum(),dict(weight=w,exact=direct,valid=keep,shift=effect,margin=margin,tv=tv,kl=kl.detach(),
        pa=p[:,a].exp(),pb=p[:,b].exp(),qa=q[:,a].exp(),qb=q[:,b].exp())

def supervised(x,seq):
    ce=F.cross_entropy(x.float(),torch.tensor(seq,device=x.device),reduction='none')
    return ce.mean(),dict(ce=ce.detach(),weight=torch.ones_like(ce))
