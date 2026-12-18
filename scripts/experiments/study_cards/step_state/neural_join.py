"""Assemble full monthly predictions. Independently verify checkpoints, rows and optimizer traces."""
from collections import defaultdict
from safetensors.numpy import load_file
import numpy as np
from .results import groups
from .metrics import compare
from .io import sha,rows,lines,use,read,write
from . import SEED
KEYS=['RNN','RNNR','ATT','ATTR','ATTO','ATTOR']
PAIRS=['RNN-RNNR','ATT-ATTR','ATTO-ATTOR','ATTO-ATT','ATTO-O','ATTO-L','L-ATT','L-RNN','RNN-PFA']
def run(out,base,*folders):
    checks=[];assembly={}
    for folder in folders:
        idx=read(use(folder,'index.json'))
        assert idx['source']==base and len(idx['seeds'])==1
        seed=idx['seeds'][0]
        assert seed not in assembly
        held={}
        for cell in idx['cells']:
            meta=read(use(folder,cell+'.json'))
            fold=int(meta['fold'].split('_')[-1])
            source=next(x for x in rows(use(base,f'splits{fold}.jsonl')) if x['fold']==meta['fold'])
            assert meta['seed']==seed and meta['train']==len(source['train']) and meta['test']==len(source['test'])
            for arm,record in meta['steps'].items():
                asset=use(folder,cell+'_'+arm+'.safetensors')
                assert sha(asset)==record['weights'] and all(np.all(np.isfinite(a)) for a in load_file(asset).values())
                assert record['epochs']==10 and record['valid']==len(source['train'])*10
                assert record['delta']>0 and record['init']!=record['final']
                assert all(r[1]>0 and r[3]>0 and r[4]<1.e-6 for r in record['history'])
                assert record['steps']==len(record['history'])
                checks.append(dict(cell=cell,arm=arm,steps=record['steps'],delta=record['delta'],before=record['before'],
                     after=record['after'],grad_error=max(r[-1] for r in record['history']),valid=record['valid']))
            values=rows(use(folder,cell+'.jsonl'))
            assert [r['i'] for r in values]==source['test']
            for r in values:
                assert r['i'] not in held and sorted(r['p'])==sorted(KEYS)
                held[r['i']]=r['p']
        assembly[seed]=held
    assert sorted(assembly)==[42,314,2026]
    full=[];meta=groups(base)
    members={r['i'] for a in meta.values() for r in a}
    assert all(set(vals)==members for vals in assembly.values())
    for group,data in meta.items():
        per_seed={}
        for seed,values in assembly.items():
            stats=compare([dict(q=r['q'],i=r['i'],u=r['u'],y=r['y'],cluster=r['cluster'],t=r['t'],fold=r['fold'],p=values[r['i']]) for r in data])
            per_seed[seed]=stats['loss']
        paired=[]
        for r in data:
            i=r['i']
            avg={k:sum(v[i][k] for v in assembly.values())/3. for k in KEYS}
            full.append(dict(r,p=avg))
            paired.append(dict(r,p=dict(avg,**{k:r['p'][k] for k in ['J','O','L','PFA','GBL','Rasch','J0','P']})))
        stats=compare(paired,[tuple(p.split('-')) for p in PAIRS],3000)
        write(out/(group+'.json'),dict(stats,per_seed=per_seed))
        print(group,{k:round(v,6) for k,v in stats['loss'].items()},stats['delta']['ATTO-ATTOR']['both'])
    lines(out/'predictions.jsonl',sorted(full,key=lambda x:x['i']))
    lines(out/'samples.jsonl',checks)
    write(out/'contrasts.json',dict(pairs=PAIRS))
    write(out/'checks.json',dict(base=base,folders=folders,models=len(checks),steps=sum(x['steps'] for x in checks),
             tokens=sum(x['valid'] for x in checks),worst_derivative=max(x['grad_error'] for x in checks),
             worst_time=max(max(x['before'][0],x['after'][0]) for x in checks),
             worst_order=max(max(x['before'][1],x['after'][1]) for x in checks)))
