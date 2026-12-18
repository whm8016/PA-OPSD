from .panel import *
def run(out):
    out.mkdir()
    import torch
    from .learn import objective,gradient
    torch.manual_seed(1216)
    for binary in [False,True]:
        for n,k in [(1,0),(4,3),(5,0),(11,5)]:
            y=torch.arange(n)
            z=torch.randn(n,16,dtype=torch.float64,requires_grad=True)
            loss=objective(z,y,k,15,binary)
            loss.backward()
            err=(z.grad-gradient(z,y,k,15,binary)).abs().max().item()
            assert err<1e-12 and z.grad[k,y[k]]<0<z.grad[k,15]
            add(out/'test.jsonl',dict(binary=binary,n=n,k=k,err=err))
    save(out/'ok.json',dict(code=sha(Path(__file__).with_name('learn.py')),cases=8))
if __name__=='__main__':run(BASE/sys.argv[1])
