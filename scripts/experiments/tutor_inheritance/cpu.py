"""Check loss algebra on actual suffix IDs with synthetic logits. Does not run Qwen."""
from .panel import *
from .loss import MODES,nll,objective
import torch
def run(o):
    o.mkdir()
    torch.manual_seed(1216)
    data=rows(o.parent/'pairs01/pairs.jsonl')
    for j in range(0,6,2):
        batch=data[j:j+2]
        n=max(len(t['tail']) for t in batch)
        targets=torch.full((2,n),-100)
        for k,t in enumerate(batch):
            for pre in [t['pre'],t['pre']+t['bad']]:
                seq=pre+t['tail']
                assert seq[-len(t['tail']):]==t['tail']
                assert seq[:-1][-len(t['tail']):]==[pre[-1]]+t['tail'][:-1]
            targets[k,-len(t['tail']):]=torch.tensor(t['tail'])
        valid=targets!=-100
        labels=targets.clone()
        vocab,labels[valid]=torch.unique(targets[valid],return_inverse=True)
        z=torch.randn((2,n,len(vocab)+1),requires_grad=True)
        alt=torch.randn(z.shape,requires_grad=True)
        raw=nll(alt,labels)
        checked={}
        for mode in MODES:
            loss,w,s=objective(z,labels,raw,mode)
            g,h=torch.autograd.grad(loss,(z,alt),allow_unused=True)
            assert h is None and not w.requires_grad and not g[~valid].count_nonzero()
            with torch.no_grad():
                ideal=z.softmax(-1)
                a,c=torch.where(valid);ideal[a,c,labels[a,c]]-=1
                ideal*=w[:,:,None]/2
                assert (g.norm(dim=-1)[valid]>0).all()
                err=float((ideal-g).abs().max())
                assert err<1e-6
                for k,m in enumerate(valid):
                    v=w[k,m];L=len(v)
                    base=torch.ones(L)/L
                    assert torch.allclose(v.sum(),torch.tensor(1.))
                    if mode=='ce':assert torch.allclose(v,base)
                    if mode=='first':assert v.argmax()==0
                    if mode=='delta':
                        gain=(s[k,m]-raw[k,m]).clamp_min(0)
                        assert torch.allclose(v,(base+gain/gain.sum())/2)
                    if mode=='shift':assert torch.allclose(v,checked['delta'][k,m].roll(L//2))
                checked[mode]=w
                add(o/'trace.jsonl',dict(batch=j//2,people=[r['i'] for r in batch],arm=mode,n=int(valid.sum()),
                    grad_error=err,other_grad=False,padding_grad=0,labels=targets.tolist(),weights=w.tolist()))
    rr=rows(o/'trace.jsonl')
    assert sum(r['n'] for r in rr if r['arm']=='ce')==276
    summary=dict(entry=digest(__file__),objective=digest(Path(__file__).with_name('loss.py')),seqs=len(data),
        modes=list(MODES),n=276,max_err=max(r['grad_error'] for r in rr),alt_grad=False,padding=0,real_model=False)
    write(o/'summary.json',summary);print(summary)
if __name__=='__main__':run(Path(sys.argv[1]))
