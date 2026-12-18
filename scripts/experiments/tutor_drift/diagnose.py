from pathlib import Path
import torch,sys
from safetensors.torch import load_file
from .branch import candidate,rows,dump
def run(root,out):
    out.mkdir()
    torch.set_num_threads(2)
    v=load_file(root/'check_full/live.safetensors')['vocab']
    counts={};miss=[]
    for i in range(0,140,4):
        f=root/f'full/batch{i:03d}.safetensors'
        t=load_file(f)
        for j,row in enumerate(rows(f.with_suffix('.jsonl'))):
            n=len(row['tokens']);mask=t['seen'][j,:n]
            y=t['y'][j,:n];z=t['logits'][j,:n];o=t['other'][j,:n];idx=t['idx'][j,:n]
            assert y.tolist()==row['tokens']
            for h,val in [('div',z/1.05),('mul',z*(1/1.05)),('mul32',z*torch.tensor(1.05).reciprocal()),('dp',(z.double()/1.05).float())]:
                x=torch.where(mask,torch.where(z<0,z*1.05,val),z)
                b=candidate(x,o,idx,v,0.)
                counts[h]=counts.get(h,0)+int((b!=y).sum())
                for k in torch.where(y!=b)[0].tolist():
                    l=x[k].argmax()
                    r=dict(j=i+j+1,k=k,ref=y[k].item(),guess=b[k].item(),edit=v[l].item(),method=h,
                       raw=z[k,l].item(),seen=mask[k,l].item(),inside=x[k,l].item(),other=o[k].item(),outside=idx[k].item())
                    miss.append(r)
    print(counts,miss[:4]);dump(out/'results.json',dict(counts=counts,miss=miss))
if __name__=='__main__':
    p=Path(sys.argv[1]);run(p,p/sys.argv[2])
