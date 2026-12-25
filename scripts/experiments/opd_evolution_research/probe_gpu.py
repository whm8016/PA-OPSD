"""Frozen teacher in four contexts. No optimizer. Full raw next-token logs, no processors."""
from pathlib import Path
import os,time,math,torch
import gpu_shared as gs
from gpu import load,save,digest

def positions(net,x,n):
    # Full vocabulary projection before slicing on both paths, including the pilot.
    return net(input_ids=x,use_cache=False).logits[:,-n:].float()

def aligned(net,seq,ids,pad):
    n=max(map(len,ids))
    assert len(ids)==2 and 1<=len(seq) and n>1 and len(seq)+n<=4096
    # The first logit of a continuation uses the last element of the exact original prefix.
    x=torch.tensor([seq+a[:-1]+[pad]*(n-len(a)) for a in ids],device='cuda')
    z=positions(net,x,n)
    assert z.shape==(2,n,net.config.vocab_size) and not z.requires_grad
    split=next(k for k,(x0,x1) in enumerate(zip(*ids)) if x0!=x1)
    common=(z[0,:split+1]-z[1,:split+1]).abs().max().item()
    assert common==0,common
    res=[]
    for i,ans in enumerate(ids):
        v=z[i,:len(ans)]
        target=torch.tensor(ans,device=v.device)
        logp=v.log_softmax(-1).gather(1,target[:,None]).flatten()
        ce=torch.nn.functional.cross_entropy(v,target,reduction='none')
        assert torch.isfinite(logp).all() and torch.equal(-logp,ce)
        res.append(dict(lp=logp.tolist(),total=logp.double().sum().item(),argmax=v.argmax(-1).tolist()))
    return res,dict(split=split,common=common)

def verify(net,seq,ids,pad):
    n=max(map(len,ids))
    x=torch.tensor([seq+a[:-1]+[pad]*(n-len(a)) for a in ids],device='cuda')
    z=positions(net,x,n)
    alt=net(input_ids=x,use_cache=False,logits_to_keep=n).logits.float()
    # Direct full output on identical input. Independent CE loop covers both lengths.
    z0=net(input_ids=x,use_cache=False).logits.float()
    assert z0.shape[1]==x.shape[1] and z0.shape[1]-n==len(seq)-1
    ok=(z0[:,len(seq)-1:]-z).abs().max().item()
    bad=(z0[:,len(seq)-2:-1]-z).abs().max().item()
    assert ok==0 and bad>1,(ok,bad)
    # Separate diagnostic for the discarded fast path. Never used in the primary statistic.
    transport=(z-alt).abs().max().item()
    diffs=[]
    for i,ans in enumerate(ids):
        indices=torch.tensor(ans,device=x.device)
        a=z[i,:len(ans)].log_softmax(-1).gather(1,indices[:,None])
        b=alt[i,:len(ans)].log_softmax(-1).gather(1,indices[:,None])
        diffs.append(float((a-b).double().sum()))
    assert torch.equal(x[0,:len(seq)],x[1,:len(seq)])
    return dict(offset=len(seq)-1,lengths=list(map(len,ids)),shift_error=ok,wrong_by_one=bad,fast_max=transport,fast_ll_diff=diffs)

@torch.no_grad()
def run(out,base,adapter):
    net,tok,pin,cfg,static=gs.initialize(out,base,adapter,False)
    assert pin['mode'] in ['pilot','full']
    torch.use_deterministic_algorithms(True)
    from contextlib import nullcontext
    bare=pin.get('teacher_mode','joint')=='base'
    layers=[m for m in net.modules() if hasattr(m,'lora_A') and 'default' in m.lora_A]
    assert len(layers)==196
    with net.disable_adapter() if bare else nullcontext():
        assert all(bool(m.disable_adapters)==bare for m in layers)
        measured=score_all(net,tok,pin,cfg,out)
        assert all(bool(m.disable_adapters)==bare for m in layers)
    assert not any(m.disable_adapters or m.training for m in layers)
    net.requires_grad_(False)
    end=gs.check_model(net,pin['snapshot'],static,False)
    save(out/'done.json',dict(api=0,updates=0,teacher=end,teacher_mode=pin['teacher_mode'],disabled=196*int(bare),
                unchanged=end==pin['snapshot'],**measured))
def score_all(net,tok,pin,cfg,out):
    t=time.time();trace=[];count=terms=0
    cases=[__import__('json').loads(line) for line in Path('tasks.jsonl').read_text('utf8').splitlines()]
    assert len(cases)==pin['size'] and cfg['trainable']==0
    for j,r in enumerate(cases):
        lens=[]
        for arm in pin['conditions']:
            x=r['prompts'][arm]
            assert tok.apply_chat_template(x['messages'],tokenize=True,add_generation_prompt=True)==x['ids']
            lens.append(len(x['ids']))
            for k,prefix in r['cuts'].items():
                seq=x['ids']+prefix
                if j==0 and arm in ['P','M'] and k!='empty':
                    trace.append(dict(k=k,arm=arm,**verify(net,seq,r['answers'],tok.pad_token_id)))
                vals,diag=aligned(net,seq,r['answers'],tok.pad_token_id)
                gs.append(out/'scores.jsonl',dict(idx=r['idx'],q=r['q'],k=k,arm=arm,offset=len(seq)-1,obs=vals,**diag))
                count+=1;terms+=sum(len(y['lp']) for y in vals)
        assert len(set(lens[1:]))==1
        if j%4==0 or j+1==len(cases):print(j+1,len(cases),count,round(time.time()-t,1),flush=True)
    assert trace
    save(out/'shift.json',trace)
    return dict(n=count,items=len(cases),terms=terms,peak=torch.cuda.max_memory_allocated(),seconds=time.time()-t)
if __name__=='__main__':gs.execute(run)
