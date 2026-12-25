"""Reproduce the second branch's train-only constrained prefixes and dual equation draws."""
from pathlib import Path
import json,time
import torch
from gpu import save
import gpu_shared as gs

def simulate(net,tok,x):
    prompt=x['prompt']
    assert tok.apply_chat_template(x['messages'],tokenize=True,add_generation_prompt=True)==prompt
    ids=torch.tensor([prompt],device='cuda')
    mask=torch.ones_like(ids); pos=torch.arange(len(prompt),device='cuda')[None,:]
    cache=None;actions=[];audit=[]
    for i,opts in enumerate(x['options']):
        r=net(input_ids=ids,attention_mask=mask,position_ids=pos,past_key_values=cache,
              use_cache=True,logits_to_keep=1)
        cache=r.past_key_values
        z=r.logits[0,-1,:].float()
        assert torch.isfinite(z).all() and not z.requires_grad
        best=int(z.argmax())
        pick=opts[int(z[opts].argmax())]
        actions.append(pick)
        audit.append(dict(top=best,chosen=pick,offset=len(prompt)-1+i,
                          legal_mass=z.softmax(-1)[opts].sum().item(),top_prob=z.softmax(-1)[best].item()))
        ids=torch.tensor([[pick]],device='cuda')
        mask=torch.cat([mask,torch.ones_like(ids)],1);pos=pos[:,-1:]+1
    return actions,audit

def score(net,pre,targets):
    a,b=targets;n=len(a)
    assert n==len(b)>2 and a[-1]==b[-1]==151645 and a!=b
    context=torch.tensor([pre+y[:-1] for y in targets],device='cuda')
    z=net(input_ids=context,attention_mask=torch.ones_like(context),use_cache=False,logits_to_keep=n).logits.float()
    i=next(i for i,(xa,xb) in enumerate(zip(a,b)) if xa!=xb)
    assert z.shape[:2]==(2,n) and torch.allclose(z[0,:i+1],z[1,:i+1],atol=.01,rtol=.001)
    y=torch.tensor(targets,device='cuda')
    lp=z.log_softmax(-1).gather(2,y[:,:,None])[:,:,0]
    check=torch.nn.functional.cross_entropy(z.transpose(1,2),y,reduction='none')
    assert torch.isfinite(lp).all() and torch.allclose(-lp,check,atol=2.e-5)
    return dict(lp=lp.tolist(),start=context.shape[1]-n,stop=context.shape[1],divergence=i)

def run(out,base,adapter):
    net,tok,pin,cfg,static=gs.initialize(out,base,adapter,False)
    assert pin['planned_updates']==0 and not net.training and cfg['trainable']==0
    tasks=[json.loads(s) for s in Path("tasks.jsonl").read_text('utf8').splitlines()]
    t=time.monotonic()
    assert len(tasks)==pin['size']
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for x in tasks:
            actions,audit=simulate(net,tok,x)
            assert len(actions)==5
            prefix=x['prompt']+actions
            scores=[score(net,prefix+tail,x['targets']) for tail in x['tails']]
            gs.append(out/'reply.jsonl',dict(idx=x['idx'],actions=actions,audit=audit,scores=scores))
            print(x['idx'],len(scores),round(time.monotonic()-t,1),flush=True)
    end=gs.check_model(net,pin["snapshot"],static,False)
    save(out/'done.json',dict(n=len(tasks),teacher=end,updates=0,api=0,unchanged=True,seconds=time.monotonic()-t))
if __name__=='__main__':gs.execute(run)
