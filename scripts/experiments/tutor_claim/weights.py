from .build import *
from safetensors.torch import load_file
import itertools,math,torch
def run(o,folder,stage):
    torch.set_num_threads(2)
    o.mkdir();b=o.parent;w='adapter_model.safetensors'
    path=PRE/'weights01/live3'/w
    assert digest(path)==read(b/(stage+'_in')/'manifest.json')['parent']
    state=load_file(str(path),device='cpu');assert len(state)==392
    vs={};checks=read(b/('audit_'+stage)/'passed.json')
    for arm,stats in checks['arms'].items():
        src=b/folder/arm/w
        r=read(b/stage/'result'/(arm+'_receipt.json'))
        assert digest(src)==r['sha']==read(b/folder/(arm+'_receipt.json'))['sha']==stats['sha']
        d=load_file(str(src),device='cpu')
        assert set(d)==set(state)
        diff=[(d[k].double()-state[k].double()).flatten() for k in sorted(state)]
        n=sum(int(bool(v.count_nonzero())) for v in diff)
        v=torch.cat(diff);vs[arm]=v
        x=float(v.norm())
        assert x>0 and math.isclose(x,r['delta'],rel_tol=.001)
        add(o/'verified.jsonl',dict(arm=arm,updated=n,values=v.numel(),delta64=x,delta32=r['delta'],sha=r['sha'],steps=r['steps']))
        print(arm,n,round(x,6))
    for a,c in itertools.combinations(vs,2):
        cos=float(torch.nn.functional.cosine_similarity(vs[a],vs[c],dim=0))
        dist=float((vs[a]-vs[c]).norm())
        add(o/'distance.jsonl',dict(a=a,b=c,cos=cos,dist=dist))
        print(a,c,round(cos,6),round(dist,6))
    write(o/'passed.json',dict(passed=True,stage=stage,vs=list(vs),sha=digest(o/'verified.jsonl')))
if __name__=='__main__':run(Path(sys.argv[1]),*sys.argv[2:])
