"""Mask exactly five scalar gradients. Frozen CPU cache, unchanged CE and dynamic pair selection."""
from pathlib import Path
import math,json,sys
import numpy as np
import torch
from safetensors.torch import load_file,save_file
from ..tutor_replay.fit import read,write,sha,SEEDS,readout,choose,loss
from ..tutor_handoff.pack import rows

def select(t):
    sizes=t['lens'].view(-1,3)
    pos=0;donors=[];others=[];starts=[];info=[]
    for j,(x,y,z) in enumerate(sizes.tolist()):
        starts.append(pos)
        o=t['y'][pos:pos+x]
        f=t['y'][pos+x:pos+x+y]
        w=t['y'][pos+x+y:pos+x+y+z]
        for off,k in enumerate(f.tolist()):
            idx=pos+x+off
            if k==22 and 22 not in o and 22 not in w:
                donors.append(idx);info.append(j)
            if k in range(15,25) and k!=22:others.append(idx)
        pos+=x+y+z
    assert len(donors)==len(set(info))==5 and pos==len(t['y'])
    return dict(targets=donors,questions=info,starts=starts,alternatives=others)

def train(t,where,seed,short,ids,mu,idx,plan):
    torch.manual_seed(seed)
    d=t['h'].shape[1]
    A=(torch.randn(d,16)/math.sqrt(d)).requires_grad_()
    B=torch.zeros(16,len(t['vocab']),requires_grad=True)
    opt=torch.optim.AdamW([A,B],lr=.003,weight_decay=0)
    def score():return readout(t,(t['h']@A)@B)[0]
    with torch.no_grad():init=score()
    steps=[];negatives=[]
    tr=torch.tensor(ids,dtype=torch.long)
    col=t['rows'][tr] if plan!='column' else torch.full_like(tr,idx)
    assert all(t['y'][tr]==t['vocab'][col]) or plan=='column'
    for epoch in range(1 if short else 3):
        with torch.no_grad():neg=choose(score())
        negatives.append(neg.tolist())
        order=torch.randperm(43) if not short else torch.tensor([0,1,2,9])
        for batch in order.split(4):
            opt.zero_grad(set_to_none=True)
            r=(t['h']@A)@B
            r.retain_grad()
            m,_=readout(t,r)
            value=loss(m,init,'live',batch,neg)
            before=[]
            def filter_grad(g):
                before.extend(g[tr,col].tolist())
                v=g.clone()
                if plan!='unmasked':v[tr,col]=0.
                return v
            r.register_hook(filter_grad)
            value.backward()
            after=r.grad[tr,col].tolist()
            assert before==after if plan=='unmasked' else not any(after)
            norm=torch.nn.utils.clip_grad_norm_([A,B],1,error_if_nonfinite=True)
            assert norm>0 and B.grad.norm()>0
            b=B.detach().clone()
            opt.step()
            steps.append(dict(ids=batch.tolist(),grad=norm.item(),before=before,after=after,loss=value.item(),dx=(B-b).detach().norm().item()))
    assert len(steps)==(1 if short else 33) and any(any(s['before']) for s in steps)
    with torch.no_grad():
        bias=mu@A@B
        seven=bias[idx].item()
        save_file(dict(A=A.detach(),B=B.detach(),vocab=t['vocab']),where.with_suffix('.safetensors'))
    rec=dict(plan=plan,seed=seed,positions=ids,cols=col.tolist(),bias7=seven,weights=sha(where.with_suffix('.safetensors')),chosen=negatives,steps=steps)
    write(where.with_suffix('.json'),rec)
    return rec

def run(root,out,short):
    out.mkdir()
    torch.set_num_threads(3)
    d=root.parent/'tutor_replay_20261216_r1/formal'
    for k in ['train.safetensors','1216_live.safetensors','1216_live.json']:
        assert sha(d/k)==read(d/'receipt.json')['hashes'][k]
    t=load_file(d/'train.safetensors')
    config={str(k):sha(k) for k in [Path(__file__),root/'梯度归因.md',d/'train.safetensors',Path(__file__).parent.parent/'tutor_replay/fit.py']}
    sel=select(t);ids=sel['targets']
    code=rows(d.parent/'input01/train.jsonl')
    assert [code[i]['j'] for i in sel['questions']]==[14,37,52,62,66]
    mu=t['h'][sel['starts']].mean(0)
    idx=t['vocab'].tolist().index(22)
    write(out/'design.json',dict(config=config,selection=sel))
    if not short:assert read(root/'creditshort02/results.json')['config']==config
    summary=[]
    for seed in SEEDS[:1] if short else SEEDS:
        keep=train(t,out/f'{seed}_original',seed,short,ids,mu,idx,'unmasked')
        test=train(t,out/f'{seed}_remove',seed,short,ids,mu,idx,'target')
        a,b=[load_file(out/f'{seed}_{n}.safetensors') for n in ['original','remove']]
        dist=math.sqrt(sum((a[k]-b[k]).double().square().sum().item() for k in ('A','B')))
        assert dist>0 and [s['ids'] for s in keep['steps']]==[s['ids'] for s in test['steps']]
        assert keep['steps'][0]['loss']==test['steps'][0]['loss']
        if not short and seed==1216:
            reference=load_file(d/'1216_live.safetensors')
            gap=max((reference[k]-a[k]).abs().max().item() for k in ('A','B'))
            print('max weight error',gap,flush=True)
            assert gap<1e-4
        result=dict(seed=seed,base=keep['bias7'],remove=test['bias7'],distance=dist)
        if not short:
            for mode in ('random','column'):
                values=[]
                for rep in range(20):
                    sub=np.random.default_rng(5681+rep).choice(sel['alternatives'],size=5,replace=False).tolist()
                    ctrl=train(t,out/f'{seed}_{mode}_{rep}',seed,False,sub,mu,idx,mode)
                    assert [s['ids'] for s in ctrl['steps']]==[s['ids'] for s in keep['steps']]
                    values.append(ctrl['bias7'])
                result[mode]=values
        summary.append(result)
        print(seed,keep['bias7'],test['bias7'],dist,flush=True)
    write(out/'results.json',dict(config=config,rows=summary,short=short))
if __name__=='__main__':
    p=Path(sys.argv[1]);run(p,p/sys.argv[2],sys.argv[3]=='short')
