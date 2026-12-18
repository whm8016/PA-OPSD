"""Contrast two grounded continuations for four naturally crossed student/exercise cells."""
import torch
import torch.nn.functional as F

def margins(ce, mask, signs):
    assert ce.shape==mask.shape and ce.shape[0]%8==0
    assert mask.any(1).all() and (ce[~mask]==0).all()
    nll=ce.sum(1)/mask.sum(1)
    terms=nll.reshape(-1,4,2)
    y=signs.reshape(-1,4)
    assert (y.abs()==1).all() and (y[:,0]==-y[:,1]).all()
    assert (y[:,0]==-y[:,2]).all() and (y[:,0]==y[:,3]).all()
    score=terms[:,:,1]-terms[:,:,0]
    return terms,score,y*score

def loss_parts(z, targets, signs, weight=1.0):
    # Each row is next-token shifted before the forward pass.
    keep=targets.ne(-100)
    ce=F.cross_entropy(z.transpose(1,2),targets,reduction='none')
    terms,s,cell=margins(ce,keep,signs)
    y=signs.reshape(-1,4)
    true=torch.where(y>0,terms[:,:,0],terms[:,:,1])
    m=cell.mean(1)
    risk=F.softplus(0.5-m)
    loss=(true.mean(1)+weight*risk).mean()
    return loss,dict(nll=terms,margin=m,s=s,cell=cell,ce=ce,keep=keep,risk=risk)

def check_gradient(z,targets,signs,record,weight):
    with torch.no_grad():
        n=len(record['margin'])
        active=record['keep']
        y=signs.reshape(n,4,1)
        direction=z.new_tensor([1.,-1.]).reshape(1,1,2)
        correct=y*direction
        scale=torch.sigmoid(0.5-record['margin']).reshape(n,1,1)
        # dloss/dCE for each of the eight possible continuations in a block.
        coeff=((correct>0).float()+weight*correct*scale)/(4*n)
        coeff=coeff.reshape(-1,1)/active.sum(1,keepdim=True)
        i,j=torch.where(active)
        k=targets[i,j]
        expected=coeff[i,0]*(torch.exp(-record['ce'][i,j])-1)
        actual=z.grad[i,j,k]
        diff=(expected-actual).abs().max().item()
        assert not torch.count_nonzero(z.grad[~active]) and diff<1e-6
        assert torch.isfinite(z.grad).all() and z.grad.norm()>0
        return dict(max_diff=diff,coeff=coeff.flatten().tolist(),target_grad=actual.tolist(),grad_norms=z.grad.norm(dim=-1).tolist())
