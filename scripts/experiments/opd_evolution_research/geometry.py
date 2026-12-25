"""Actual effective LoRA changes. Recover update-vector angles from pairwise Gram traces."""
from .common import *
from .study_check import weightpath
from .free import parent
from safetensors import safe_open
from contextlib import ExitStack
from itertools import combinations
import statistics as stat
from collections import defaultdict
import math,numpy as np
def product_d2(x,y):
    a,b=x;u,v=y
    # (BA - VU) = [B -V] [A ; U]
    c=np.concatenate((a,u))
    d=np.concatenate((b,-v),axis=1).T
    gram=lambda w:np.einsum('ak,bk->ab',w,w)
    return 4.*float((gram(c)*gram(d)).sum())
def dist(handles):
    keys=sorted(next(iter(handles.values())).keys())
    assert len(keys)==392 and all(sorted(z.keys())==keys for z in handles.values())
    checked=0;changes=[]
    for k in keys:
        if '.lora_A.' not in k:continue
        kb=k.replace('.lora_A.','.lora_B.')
        mats={lab:tuple(store.get_tensor(n).astype(np.float64) for n in [k,kb]) for lab,store in handles.items()}
        assert all(a.shape[0]==b.shape[1]==8 for a,b in mats.values())
        for a,b in combinations(mats,2):
            d=product_d2(mats[a],mats[b])
            assert d>=-1.e-12
            changes.append(dict(layer=k.rsplit('.lora_A.',1)[0],a=a,b=b,sq=max(0,d)))
        checked+=1
    assert checked==196
    return changes
def run(out,verified):
    meta=read(use(verified,'verified.json'));assert meta['ok']
    weights=read(use(verified,'weights.json'))
    stage=meta['stage'];source=read(ROOT/stage/'payload/bind.json')
    models=dict(start=source['parents'][meta['seed']],**weights)
    assert source['snapshot']==parent()['weights']
    with ExitStack() as stack:
        handles={}
        for name,v in models.items():
            p=weightpath(v);k='adapter_model.safetensors'
            assert sha(p/k)==v['files'][k]
            conf=read(p/'adapter_config.json')
            assert conf['lora_alpha']==16 and conf['r']==8 and not conf.get('use_rslora') and not conf.get('use_dora')
            handles[name]=stack.enter_context(safe_open(str(p/k),framework='np'))
        points=dist(handles)
    lines(out/'layers.jsonl',points)
    def distance(a,b):return math.sqrt(math.fsum(x['sq'] for x in points if {x['a'],x['b']}=={a,b}))
    summaries={};detail=[]
    for name in weights:
        m=meta['models'][name];d=distance('start',name)
        assert math.isclose(m['delta']['effective_l2'],d,rel_tol=1e-5)
        records=m['first_per_batch'];ratio=[s['kl']/s['ce'] for s in records]
        cos=[s['cos'] for s in records if s['cos'] is not None]
        assert all(abs(c)<=1.00001 for c in cos)
        stats=dict(update=d,n=len(records),ratio_median=stat.median(ratio),
             ratio_range=[min(ratio),max(ratio)],opposing=sum(c<0 for c in cos),
             cos_median=stat.median(cos) if cos else None,clipped=sum(g>source['clip'] for g in m['grads']))
        summaries[name]=stats
        for j,z in enumerate(records,1):
            batch=source['order'][meta['seed']][j-1]
            detail.append(dict(key=name,idx=batch['ids'][0],step=j,ratio=ratio[j-1],**z,global_norm=m['grads'][j-1]))
    pairs=[]
    for a,b in combinations(weights,2):
        d=distance(a,b);x=distance('start',a);y=distance('start',b)
        angle=(x*x+y*y-d*d)/(2*x*y)
        assert abs(angle)<=1.00001
        pairs.append(dict(a=a,b=b,distance=d,cos=angle,d_over_a=d/x))
    lines(out/'samples.jsonl',detail)
    write(out/'report.json',dict(verified=verified,phase=meta['phase'],stage=stage,summaries=summaries,pairs=pairs,
                    convention='effective Frobenius for all products, KL/CE gradient for first person per step only',api=0,steps=0))
    print(summaries);print(pairs)
