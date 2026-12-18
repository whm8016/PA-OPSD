"""Can the full update beat a *trained* unconditional vocabulary correction?"""
from pathlib import Path
import sys,math
import torch
from .cv import SEEDS,subset,fit,load_file,save_file,read,write,sha,rows

def transform(t,u,mode):
    start=(t['lens'].cumsum(0)-t['lens'])[::3]
    mu=t['h'][start].mean(0)
    def new(h):
        if mode=='constant':return mu.expand_as(h)
        if mode=='center':return h-mu
        raise ValueError(mode)
    ratio=(t['h'].double().norm()/new(t['h']).double().norm()).float()
    assert ratio.isfinite() and ratio>0
    left={**t,'h':new(t['h'])*ratio}
    right={**u,'h':new(u['h'])*ratio}
    err=float((left['h'].double().norm()/t['h'].double().norm()-1).abs())
    assert err<1e-6,err
    if mode=='center':assert left['h'][start].mean(0).abs().max()<.0001
    return left,right,mu,ratio

def run(root,src,out,short):
    out.mkdir()
    torch.set_num_threads(3)
    info=read(src/'done.json')
    file=next(Path(f) for f in info['hashes'] if f.endswith('train.safetensors'))
    assert sha(file)==info['hashes'][str(file)]
    for k,h in info['files'].items():assert sha(src/k)==h
    t=load_file(file)
    hashes={str(x):sha(x) for x in [file,Path(__file__),Path(__file__).with_name('cv.py'),src/'done.json',root/'训练时去偏.md']}
    if not short:assert read(root/(src.name+'_centershort02')/'done.json')['hashes']==hashes
    for fold in range(1 if short else 5):
        original=src/f'fold{fold}';ix=read(original/'index.json')
        a,b=[ix[k][:4] if short else ix[k] for k in ('train','held')]
        if short:
            data=rows(root.parent/'tutor_replay_20261216_r1/input01/train.jsonl')
            v=torch.tensor(sorted({k for i in a for y in data[i]['edits'] for k in y}))
        else:v=torch.tensor(ix['active'])
        tt,uu=[subset(t,g,v) for g in [a,b]]
        for mode in ['constant','center']:
            d=out/mode/f'fold{fold}';d.mkdir(parents=True)
            tr,dev,mu,ratio=transform(tt,uu,mode)
            save_file(dict(center=mu,scale=ratio),d/'transform.safetensors')
            write(d/'index.json',dict(train=a,held=b,active=v.tolist(),scale=float(ratio)))
            for seed in SEEDS[:1] if short else SEEDS:
                for arm in ['ce','both','drift']:
                    obj,_=fit(tr,dev,arm,seed,d,None,short)
                    if not short:
                        r=read(original/f'{seed}_{arm}.json')
                        assert r['init']==obj['init'] and r['probe']==obj['probe']
                        assert [s['ids'] for s in obj['steps']]==[s['ids'] for s in r['steps']]
            print(fold,mode,float(ratio),obj['steps'][0]['grad'],obj['norm'],flush=True)
    write(out/'done.json',dict(short=short,hashes=hashes,files={str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file()}))
if __name__=='__main__':
    root=Path(sys.argv[1]);run(root,root/sys.argv[3],root/sys.argv[2],sys.argv[4]=='short')
