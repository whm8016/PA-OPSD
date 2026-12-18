"""CPU-only synthetic logits. Actual positions, actual target ids, reduced vocabulary."""
from .panel import *
import torch
from .objective import bounds,span_loss
from ..pivot_math import learn

def run(out):
    out.mkdir()
    p=BASE/'spans01'
    checked(p)
    torch.manual_seed(1217)
    torch.set_num_threads(1)
    train,keep=[rows(p/(a+'.jsonl')) for a in ('repair','keep')]
    assert len(train)==len(keep)==16
    errors=[]
    totals={}
    for i,x in enumerate(train+keep):
        y=x['tokens']
        full=x['prompt']+x['context']+y
        # Build a compact vocabulary for an independent analytic derivative.
        codes=sorted(set(y+[x.get('bad',-1),-2,-3]))
        ix=[codes.index(t) for t in y]
        rec=dict(x,tokens=ix)
        if i<16:rec['bad']=codes.index(x['bad'])
        z=torch.randn(len(full),len(codes),dtype=torch.float64,requires_grad=True)
        pos=bounds(rec)
        assert full[pos.start+1:pos.stop+1]==y and pos.stop==len(full)-1
        for w in (0,1):
            value=span_loss(z[pos],rec,w)
            grad,=torch.autograd.grad(value,z)
            exp=torch.zeros_like(grad)
            v=z.detach()[pos]
            # Reference derivative on the whole sequence, including outside the target.
            g=v.softmax(-1)
            g[range(len(ix)),ix]-=1
            g*= (0.5 if i<16 else w)/(4*len(ix))
            if i<16:
                bad=rec['bad']
                s=v[0,[ix[0],bad]].softmax(0)[1]/8
                g[0,bad]+=s
                g[0,ix[0]]-=s
                assert grad[pos.start,bad]>0
            exp[-len(ix)-1:-1]=g
            err=float((grad-exp).abs().max())
            errors.append(err)
            assert err<1e-12 and not grad[:pos.start].count_nonzero() and not grad[pos.stop:].count_nonzero()
            if i<16 or w:
                assert (grad[pos][range(len(ix)),ix]<0).all()
            else:
                assert not grad.count_nonzero() and not value.item()
            totals.setdefault(str(w),[]).append(value.item())
            add(out/'grad.jsonl',dict(id=x['id'],task=x['task'],step=(i%16)//4+1,weight=w,
                begin=pos.start,end=pos.stop,n=len(y),loss=value.item(),err=err))
    assert totals['0'][:16]==totals['1'][:16]
    print('CPU synthetic',len(errors),max(errors))
    write(out/'done.json',dict(api=0,steps=0,source=digest(p/'done.json'),entry=digest(__file__),
        loss=digest(Path(__file__).with_name('objective.py')),base=digest(learn.__file__),
        cases=len(errors),max_error=max(errors),hashes={'grad.jsonl':digest(out/'grad.jsonl')}))
if __name__=='__main__':run(BASE/sys.argv[1])
