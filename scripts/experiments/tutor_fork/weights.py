from .bank import *
from safetensors.torch import load_file
import torch,math
def run(o,folder,stage):
    torch.set_num_threads(2);o.mkdir();b=o.parent;w='adapter_model.safetensors'
    path=B/'weights02/omit149'/w
    assert digest(path)==read(b/(stage+'_in')/'manifest.json')['parent']
    state=load_file(str(path),device='cpu')
    assert len(state)==392
    vs={}
    for arm in ['pair','token','equation','legacy']:
        src=b/folder/arm/w
        r=read(b/stage/'result'/(arm+'_receipt.json'))
        assert digest(src)==r['sha']==read(b/folder/(arm+'_receipt.json'))['sha']
        d=load_file(str(src),device='cpu')
        assert set(d)==set(state)
        diff=[(d[k].double()-state[k].double()).flatten() for k in sorted(state)]
        n=sum(int(bool(v.count_nonzero())) for v in diff)
        v=torch.cat(diff);vs[arm]=v
        x=float(v.norm())
        assert x>0 and math.isclose(x,r['delta'],rel_tol=.001)
        add(o/'verified.jsonl',dict(arm=arm,updated=n,values=v.numel(),delta64=x,delta32=r['delta'],grad=r['norm'],error=r['err'],shift=r['shift'],loss=r['loss'],labels=len(r['labels']),gap=r['after']['gap']))
        print(arm,n,round(x,6),round(r['norm'],5),r['err'],round(r['shift'],3),r['after']['gap'])
    for a,b in itertools.combinations(vs,2):
        cos=float(torch.nn.functional.cosine_similarity(vs[a],vs[b],dim=0))
        assert -1<=cos<=1
        add(o/'cos.jsonl',dict(a=a,b=b,cos=cos))
if __name__=='__main__':run(Path(sys.argv[1]),*sys.argv[2:])
