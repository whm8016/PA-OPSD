from .cv import load_file,subset,torch,write,read
from pathlib import Path
import sys
def run(root,dest):
    dest.mkdir()
    torch.set_num_threads(3)
    t=load_file(root.parent/'tutor_replay_20261216_r1/fit01/train.safetensors')
    out=[]
    for f in range(5):
        r=read(root/f'small01/fold{f}/index.json')
        u=subset(t,r['train'],torch.tensor(r['active']))
        h=u['h']
        ix=(u['lens'].cumsum(0)-u['lens'])[::3]
        mu=h[ix].mean(0)
        for name,z in [('constant',mu.expand_as(h)),('center',h-mu)]:
            a=h.norm()/z.norm()
            b=(h.double().norm()/z.double().norm()).float()
            errors=lambda k:[(x(z*k).norm()/x(h).norm()-1).abs().item() for x in [lambda x:x,lambda x:x.double()]]
            out.append(dict(fold=f,mode=name,original=errors(a),updated=errors(b),scale0=a.item(),scale1=b.item()))
    print(out[0],max(r['updated'][1] for r in out));write(dest/'results.json',out)
if __name__=='__main__':
    root=Path(sys.argv[1]);run(root,root/sys.argv[2])
