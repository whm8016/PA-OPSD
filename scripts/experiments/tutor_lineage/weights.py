from pathlib import Path
import sys,math,numpy as np
from safetensors.numpy import load_file
from .retrieve import hashfile
from ..tutor_repair.task import read,rows,write,digest
from ..tutor_handoff.pack import G

def run(dest):
    dest.mkdir()
    o=dest.parent
    paths={'parent':G/'adapter/adapter_model.safetensors'}
    assert hashfile(paths['parent'])=='d4af9ecd9dc0febf5244995511b476e507efcb4f88eeefb5ed496cca722ac2f0'
    for d in sorted(o.glob('weights*')):
        if not (d/'download.jsonl').is_file():continue
        for row in rows(d/'download.jsonl'):
            tag=row['tag']
            f=d/tag/'adapter_model.safetensors'
            r=o/row['run']/'result'/(tag+'_receipt.json')
            if r.exists():assert digest(r)==digest(d/r.name)
            assert hashfile(f)==read(d/r.name)['sha']==row['sha']
            paths[('short' if row['run']=='smoke02' else tag)]=f
    def diff(x,y):
        a,b=load_file(paths[x]),load_file(paths[y])
        assert len(a)==392 and a.keys()==b.keys()
        change={k:float(np.linalg.norm((a[k].astype(np.float64)-b[k]).ravel())) for k in a}
        return dict(changed=sum(v>0 for v in change.values()),l2=math.sqrt(sum(v*v for v in change.values())))
    d={}
    for t in paths:
        if t=='parent':continue
        d[t]=diff('parent',t)
        assert d[t]['changed']==392
    for k in [1,2,3]:
        if 'frozen'+str(k) in paths:
            k=str(k);d['live_vs_frozen'+k]=diff('live'+k,'frozen'+k)
    assert d['live_vs_frozen1']['changed']==0
    write(dest/'verified.json',d)
    print(d)
if __name__=='__main__':run(Path(sys.argv[1]))
