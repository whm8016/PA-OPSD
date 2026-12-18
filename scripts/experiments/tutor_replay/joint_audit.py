"""Independent replay of the frozen Joint-42 output-layer experiment."""
from pathlib import Path
import sys, math, json
import torch
from safetensors.torch import load_file
from ..tutor_handoff.pack import rows,dump,digest,load,write,G

def decode(table,weights):
    """Direct log-domain denominator, without segment_reduce or the training code."""
    h=table["h"].double()
    dv=(h@weights["A"].double())@weights["B"].double()
    active=table["logits"].double()+dv
    denom=torch.cat((active,table["rest"][:,None].double()),1).logsumexp(1)
    wanted=table['base'].double().clone()
    ix=table['rows']
    valid=ix>=0
    wanted[valid]=active[valid,ix[valid]]
    score=wanted-denom
    m=torch.stack([x.mean() for x in score.split(table['lens'].tolist())]).view(-1,3)
    return m

def independent_grad(t,g,seed,ids,route):
    """Analytical gradient of the first batch at the zero residual."""
    h=t['h'];v=t['vocab'];width=h.shape[1]
    torch.manual_seed(seed)
    A=torch.randn(width,16)/math.sqrt(width)
    assert torch.randperm(len(g))[:4].tolist()==ids
    target=(torch.tensor(g)[:,2]>torch.tensor(g)[:,0]).long()*2
    assert target.tolist()==route
    # Negative CE derivative for the chosen wrong branch and double CE for the fix.
    # At initialization, beta=2 yields beta*sigmoid(0)=1 for each preference pair.
    c=torch.zeros(len(g),3,dtype=torch.double)
    c[ids,1]=2
    c[ids,target[ids]]=-1
    c=c.flatten()/t['lens']/len(ids)
    w=torch.repeat_interleave(c,t['lens'])
    z=t['logits'].double()
    prob=torch.cat((z,t['rest'].double()[:,None]),1).softmax(1)[:,:-1].contiguous()
    assert t['rows'].min()>=0
    prob[torch.arange(len(w)),t['rows']]-=1
    dB=(h.double()@A.double()).T@(w[:,None]*prob)
    return dB.norm().item()

def run(root,name,out):
    out.mkdir()
    torch.set_num_threads(3)
    d=root/name
    v=load(d/'verified.json')
    receipt=load(d/'receipt.json')
    assert digest(d/'receipt.json')==v['receipt']
    assert all(digest(d/k)==x for k,x in receipt['hashes'].items())
    assert receipt['cfg']==load(root/'replay.json')
    assert receipt['cfg']['adapter']==digest(G/'adapter/adapter_model.safetensors')
    short=name=='smoke'
    sets=[rows(root/f'input01/{k}.jsonl') for k in ['train','dev']]
    tr,dev=[s[:4] if short else s for s in sets]
    t,u=[load_file(d/f'{s}.safetensors') for s in ['train','probe']]
    vocab=sorted(set(i for x in tr for y in x['edits'] for i in y))
    for tab,data in [(t,tr),(u,dev)]:
        assert tab['vocab'].tolist()==vocab
        assert [len(s) for x in data for s in x['edits']]==tab['lens'].tolist()
        assert tab['y'].tolist()==[i for x in data for s in x['edits'] for i in s]
        assert tab['h'].shape[1]==3584
        assert torch.allclose(tab['h'].square().mean(1),torch.ones(len(tab['h'])),atol=1e-5)
    arms=['live','fixed','ce','original','wording','both','sham/1216_ce','sham/1216_live']
    reports={};obj={};wts={}
    for arm in arms:
        key=arm if '/' in arm else '1216_'+arm
        rec=obj[arm]=load(d/(key+'.json'))
        weight=wts[arm]=load_file(d/(key+'.safetensors'))
        assert weight['vocab'].tolist()==vocab and rec['sha']==digest(d/(key+'.safetensors'))
        assert all(s['lr']==.003 and s['grad']>0 and s['deltaB']>0 for s in rec['steps'])
        if not short:assert rec['steps'][1]['gradA']>0
        want=torch.tensor(rec['epochs'][-1]['dev']['mean'],dtype=torch.double)
        got=decode(u,weight)
        diff=(want-got).abs().max().item()
        assert diff<1e-4,diff
        order=[0,2,1] if '/' in arm else [0,1,2]
        h=decode(t,weight)[:,order]
        gap=(h-torch.tensor(rec['epochs'][-1]['train']['mean'],dtype=torch.double)).abs().max().item()
        assert gap<1e-4,gap
        reports[arm]=dict(delta=rec['distance'],min_grad=min(s['grad'] for s in rec['steps']),train_gap=gap,dev_gap=diff,
                     steps=len(rec['steps']),changed=[e['changed'] for e in rec['epochs']])
    live=obj['live'];frozen=obj['fixed']
    step=live['steps'][0]
    expected=independent_grad(t,live['init']['mean'],1216,step['ids'],live['epochs'][0]['chosen'])
    assert abs(expected-step['grad'])<.0001
    for a0 in obj.values():assert [s['ids'] for s in a0['steps']]==[s['ids'] for s in live['steps']]
    for e,fr in zip(live['epochs'],frozen['epochs']):
        assert e['chosen']==[2 if p[2]>p[0] else 0 for p in e['pre']]
        assert fr['chosen']==frozen['epochs'][0]['chosen']
        assert sum(i!=j for i,j in zip(e['chosen'],fr['chosen']))==e['changed']
    delta=math.sqrt(sum((wts['live'][k].double()-wts['fixed'][k].double()).square().sum().item() for k in ['A','B']))
    assert delta>0 or not any(reports['live']['changed'])
    result=dict(source=digest(d/'verified.json'),entry=digest(Path(__file__)),active_rows=len(vocab),train=len(tr),dev=len(dev),
             analytic=expected,autograd=step['grad'],weight_distance=delta,arms=reports)
    dump(out/'check.json',result)
    print(result['analytic'],result['autograd'],delta,reports['live'])
if __name__=='__main__':
    root=Path(sys.argv[1]);run(root,sys.argv[3],root/sys.argv[2])
