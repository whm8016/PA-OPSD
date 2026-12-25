"""P0. No optimizer or parameter gradients. A short VJP only on a detached distribution."""
from scripts.experiments.study_cards.plan_a import train as tr, warm
import copy,torch,time

def branch(x,c):
    t=copy.deepcopy(x['teacher'])
    t[-1]['content']+=x['variants'][c]
    return t

@torch.no_grad()
def values(logits,seq,j):
    assert len(logits)==len(seq)
    labels=torch.as_tensor(seq,device=logits.device,dtype=torch.long)
    scores=-torch.nn.functional.cross_entropy(logits.float(),labels,reduction='none')
    assert torch.isfinite(scores).all()
    return dict(total=scores.sum().item(),avg=scores.mean().item(),score=scores.tolist()), logits[j].float().clone()

def derivative(qlog,plog,a,b):
    with torch.enable_grad():
        detached=qlog.detach().clone().requires_grad_()
        lp=plog.detach().log_softmax(-1)
        prob=lp.exp()
        kl=(prob*(lp-detached.log_softmax(-1))).sum()
        grad,=torch.autograd.grad(kl,detached)
        err=(grad-(detached.detach().softmax(-1)-prob)).abs().max().item()
        assert err<2.e-6 and kl.isfinite() and kl.item()>-3e-5
        j=[a,b]
        return dict(div=kl.item(),q=qlog.log_softmax(-1)[j].tolist(),p=lp[j].tolist(),
            dq=grad[j].tolist(),favor=(grad[b]-grad[a]).item(),err=err,norm=grad.norm().item())

@torch.no_grad()
def run(net,tok,rows,out):
    net.eval()
    tic=time.time()
    for ii,x in enumerate(rows):
        good,bad,pre=x['good'],x['bad'],x['pre']
        p=tr.op.ids(tok,x['public'])+pre
        assert bad is not None or (not pre and len(set(x['variants'].values()))==1)
        j=next((k for k,(a,b) in enumerate(zip(good,bad or [])) if a!=b),None)
        assert (j is None)==(bad is None)
        k=j or 0
        qg,q=values(tr.op.logits(net,p,good),good,k)
        if bad:
            qb,q2=values(tr.op.logits(net,p,bad),bad,k)
            # Independent suffix lengths can change BF16 kernels. Use a common last-position
            # forward with neither continuation present for the comparison at divergence.
            single=tr.op.logits(net,p+good[:k],[good[k]])[0].float()
            gap=max((single-q).abs().max().item(),(single-q2).abs().max().item())
            q=single
            pair=[good[k],bad[k]]
        else:
            qb=None
            gap=0
            pair=[good[0],int(q.argmax().item())]
        outrow=dict(i=x['i'],id=x['id'],kind=x['kind'],q=x['q'],prompt=p,split=j,
            pair=pair,student=dict(g=qg,b=qb,kernel_gap=gap),variants={})
        for c in 'ABCDEF' if bad else 'A':
            t=tr.op.ids(tok,branch(x,c))+pre
            assert max(len(t),len(p))+max(len(good),len(bad or []))<=32768
            g,r=values(warm.reference(net,t,good),good,k)
            if bad:
                b,r2=values(warm.reference(net,t,bad),bad,k)
                single=warm.reference(net,t+good[:k],[good[k]])[0].float()
                diff=max((single-r).abs().max().item(),(single-r2).abs().max().item())
                r=single
            else:b,diff=None,0.
            v=derivative(q,r,*pair)
            outrow['variants'][c]=dict(prompt=t,g=g,b=b,kernel_gap=diff,**v)
        assert all(p.grad is None for p in net.parameters())
        tr.append(out/'scores.jsonl',outrow)
        if ii<4 or (ii+1)%8==0:print('probe',ii+1,round(time.time()-tic,1),flush=True)
