"""Single-step GRPO (one epoch, beta=0) on paired-order XES first sentences."""
import argparse,math,re,time
from pathlib import Path
import torch

def nums(t):
    return set(re.findall(r'\d+(?:\.\d+)?',t))

def reward(item,text):
    r=item['public']
    a,b=r['history'][item['index']],r['history'][1-item['index']]
    pos,neg,now=map(nums,[a,b,r['now']])
    first=re.split(r'[。？！\n]|这次|这回|现在|本题',text)[0]
    seen=nums(first)
    assert pos-neg-now and neg-pos-now
    # Give partial credit for grounding without rewarding enumeration of both records.
    if seen & (neg-pos-now):return -1.
    if not seen & (pos-neg-now):return 0.
    return .75 if seen-pos else 1.

def advantages(scores):
    avg=sum(scores)/len(scores)
    std=math.sqrt(sum((x-avg)**2 for x in scores)/len(scores))
    return [(x-avg)/(std+1e-6) for x in scores]

def policy_loss(logits,targets,adv,old=None):
    ids=torch.tensor(targets,device=logits.device)
    logp=logits.float().log_softmax(-1).gather(-1,ids[:,None]).flatten()
    # One update per draw. Old policy is the exact same weights until opt.step().
    ratio=(logp-(logp.detach() if old is None else old.detach())).exp()
    return -torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()

def generate(m,tok,batch):
    m.eval()
    prompts=[r['p'] for r in batch for _ in range(4)]
    w=max(map(len,prompts))
    x=torch.tensor([[tok.eos_token_id]*(w-len(p))+p for p in prompts],device='cuda')
    mask=torch.tensor([[0]*(w-len(p))+[1]*len(p) for p in prompts],device='cuda')
    from transformers import GenerationConfig
    stops=m.generation_config.eos_token_id or tok.eos_token_id
    gc=GenerationConfig(do_sample=True,temperature=1.,top_k=0,top_p=1.,pad_token_id=tok.eos_token_id,
                        eos_token_id=stops,max_new_tokens=24,use_cache=True)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        y=m.generate(x,attention_mask=mask,generation_config=gc)
    m.train()
    stops={stops} if isinstance(stops,int) else set(stops)
    return [s[:next((i+1 for i,t in enumerate(s) if t in stops),len(s))] for s in y[:,w:].tolist()]

def run(args):
    from cf_choice import init,prepare,data,op,write,evaluate,TRAIN,DEV
    out=Path(args.name);out.mkdir()
    m,tok,rev=init()
    train,test=prepare(tok)
    lessons=data.read_json(Path('lesson.json'))
    if args.smoke:train=train[:8];test=test[:16]
    params=[p for p in m.parameters() if p.requires_grad]
    assert all('.lora_' in k for k,p in m.named_parameters() if p.requires_grad)
    opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0)
    data.write_json(out/'config.json',dict(args=vars(args),train=TRAIN,dev=DEV,base=rev,
        ids=[r['id'] for r in train],init=42,limit=24,dev_limit=48,group=4,epochs=1,beta=0,clip=.2,
        source={k:data.digest(Path(k+'.py')) for k in ('cf_grpo','cf_choice','cf_public','cf_train','cf_two_history')}))
    for r in train:write(out/'inputs.jsonl',r)
    steps=0;started=time.time()
    for i in range(0,len(train),4):
        batch=train[i:i+4]
        torch.manual_seed(args.seed+i)
        opt.zero_grad(set_to_none=True)
        seqs=generate(m,tok,batch)
        assert len(seqs)==16
        anchor=None;live=0
        for j,r in enumerate(batch):
            item=lessons[i+j]
            assert item['public']['id']==r['id']
            samples=seqs[4*j:4*j+4]
            texts=[tok.decode(s,skip_special_tokens=True) for s in samples]
            scores=[reward(item,t) for t in texts]
            adv=advantages(scores)
            live+=int(max(scores)>min(scores))
            for s,t,v,a in zip(samples,texts,scores,adv,strict=True):
                direct=err=0.
                if a:
                    x=op.logits(m,r['p'],s)
                    if anchor is None:
                        with torch.no_grad(),m.disable_adapter():
                            prior=op.logits(m,r['p'],s).cpu()
                        anchor=r,s,x.detach().cpu()
                        if args.smoke:
                            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                                full=m(input_ids=torch.tensor([r['p']+s[:-1]],device='cuda'),use_cache=False).logits[0]
                                expected=full[len(r['p'])-1:]
                                tv=(expected.float().softmax(-1)-x.float().softmax(-1)).abs().sum(-1).max().item()/2
                                assert tv<.05
                                write(out/'alignment.jsonl',dict(tv=tv))
                                del full,expected
                    x.retain_grad()
                    (policy_loss(x,s,a)/16).backward()
                    with torch.no_grad():
                        expected=x.float().softmax(-1)
                        expected[torch.arange(len(s)),torch.tensor(s,device=x.device)]-=1
                        expected*=a/(16*len(s))
                        err=(x.grad.float()-expected).abs().max().item()
                        assert torch.allclose(x.grad.float(),expected,rtol=.01,atol=1e-5)
                        direct=x.grad.float().norm().item()
                        assert direct>0
                    del x,expected
                write(out/'rollouts.jsonl',dict(id=r['id'],tokens=s,response=t,reward=v,adv=a,direct=direct,err=err))
        grad=delta=0.
        if anchor is not None:
            r,s,old=anchor
            grad=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True).item()
            opt.step();steps+=1
            with torch.no_grad():
                with m.disable_adapter():assert torch.equal(prior,op.logits(m,r['p'],s).cpu())
                delta=(op.logits(m,r['p'],s).cpu().float()-old.float()).norm().item()
            assert grad>0 and delta>0
        write(out/'steps.jsonl',dict(batch=i//4+1,updates=steps,live=live,grad=grad,delta=delta,
              lr=opt.param_groups[0]['lr'],nt=sum(map(len,seqs))))
        print(i+4,steps,live,round(time.time()-started,1),grad,delta,flush=True)
    assert steps>0
    norms=op.baseline.update_norms(m)
    assert all(x['frobenius']>0 for x in norms.values())
    m.eval();m.save_pretrained(out/'adapter')
    r=train[0];s=r['ref']
    with torch.no_grad():
        x=op.logits(m,r['p'],s)
        m.load_adapter(out/'adapter',adapter_name='check')
        m.set_adapter('check');m.eval()
        assert torch.equal(x,op.logits(m,r['p'],s))
    data.write_json(out/'receipt.json',dict(steps=steps,norms=norms,reload=True,sha=data.digest(out/'adapter/adapter_model.safetensors'),peak=torch.cuda.max_memory_allocated()))
    evaluate(test,out/'readout.jsonl',tok,m)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args())