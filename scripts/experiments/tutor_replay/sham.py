"""Counterexample: make a real wrong paraphrase the positive. No deployment."""
from pathlib import Path
import sys,torch
from .fit import read,write,sha,load_file,fit,SEEDS

def permute(t,order):
    sizes=t['lens']
    inds=torch.arange(len(sizes)).reshape(-1,3)[:,order].flatten()
    pos=torch.cat([torch.arange(len(t['y'])).split(sizes.tolist())[i] for i in inds])
    return {k:(x if k=='vocab' else x[inds] if k=='lens' else x[pos]) for k,x in t.items()}

def run(root,out):
    src=root/'fit01'
    assert all(sha(src/k)==v for k,v in read(src/'done.json')['files'].items())
    out.mkdir()
    torch.set_num_threads(3)
    t,u=[load_file(src/f'{k}.safetensors') for k in ('train','dev')]
    for name,order,arms in [('wrong',[0,2,1],['ce','live','wording']),('copy',[1,0,2],['ce'])]:
        d=out/name;d.mkdir()
        new=permute(t,order)
        check=permute(new,order)
        assert all(torch.equal(v,check[k]) for k,v in t.items())
        for s in SEEDS:
            for a in arms:
                fit(new,u,d,a,s,False)
                x,y=[read(p/f'{s}_{a}.json') for p in (d,src)]
                assert x['dev0']==y['dev0'] and [i['ids'] for i in x['steps']]==[i['ids'] for i in y['steps']]
                assert x['init']['mean']==[[r[i] for i in order] for r in y['init']['mean']]
    write(out/'done.json',dict(source=sha(src/'done.json'),entry=sha(Path(__file__)),plan=sha(root/'反证约定.md'),files={str(p.relative_to(out)):sha(p) for p in out.glob('*/*')}))
if __name__=='__main__':
    root=Path(sys.argv[1]);run(root,root/sys.argv[2])
