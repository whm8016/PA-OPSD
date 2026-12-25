"""Continue only the already observed greedy heads. This process sees no proposed replacement spans."""
import json
import time
from boot import net,tok,parent,cfg,read,out,start,torch,transformers,dtype,warm,tr,space
from revisit_gpu import load_adapters,verify_weights

EOS=(151643,151645)
TEACH=("neutral","rule","review")
STUD=("base","ce","mix","kl")


def chunks(data,local):
    # Preserve the exact technical batch in the full run.
    pilot=[x for x in data if x["i"] in cfg["smoke_people"] and x["local"]==local]
    assert len(pilot)==(3 if local else 1)
    yield pilot
    rest=[x for x in data if x["i"] not in cfg["smoke_people"] and x["local"]==local]
    for j in range(0,len(rest),cfg["batch"]):
        yield rest[j:j+cfg["batch"]]


@torch.inference_mode()
def predict(batch,a,key):
    prompts=[]
    checked=0
    for x in batch:
        spec=x["starts"][a]
        assert set(spec)=={"prompt","head"}
        ctx=spec["prompt"]+x["prefix"]
        argmax=spec["head"]
        assert 0<=argmax<151643 and not set(EOS).intersection(x["prefix"])
        if cfg["smoke"] and x["local"]:
            fresh=tr.op.logits(net,ctx,[tok.eos_token_id])[0]
            assert len(fresh)==152064 and int(fresh.argmax())==argmax
            assert fresh.isfinite().all() and not fresh.requires_grad
            del fresh
            checked+=1
        prompts.append(ctx+[argmax])
    n=len(prompts)
    width=max(len(p) for p in prompts)
    assert width+cfg["limit"]<=32768 and n<=4
    free,commit=space()
    assert free>=2*2**30 and commit>=4*2**30,(free,commit)
    words=torch.full((n,width),tok.eos_token_id,dtype=torch.long,device="cuda")
    mask=torch.zeros_like(words)
    for i,p in enumerate(prompts):
        words[i,-len(p):]=words.new_tensor(p)
        mask[i,-len(p):]=1
    pos=(mask.cumsum(-1)-1).masked_fill(mask==0,1)
    for i,p in enumerate(prompts):
        assert words[i][mask[i].bool()].tolist()==p and pos[i,-1].item()==len(p)-1
    tokens=[[x[-1]] for x in prompts]
    pairs=[[] for _ in range(n)]
    ended=[False]*n
    model=net.get_base_model()
    chunk=128
    with torch.autocast("cuda",dtype=dtype):
        cache=transformers.DynamicCache(config=net.config)
        for begin in range(0,width-1,chunk):
            stop=min(begin+chunk,width-1)
            model.model(input_ids=words[:,begin:stop],attention_mask=mask[:,:stop],
                position_ids=pos[:,begin:stop],past_key_values=cache,
                cache_position=torch.arange(begin,stop,device=words.device),use_cache=True)
            assert cache.get_seq_length()==stop
        torch.cuda.empty_cache()
        current=words[:,-1:]
        checks=0
        for j in range(cfg["limit"]-1):
            idx=width+j-1
            assert cache.get_seq_length()==idx and mask.shape==(n,idx+1)
            step_pos=pos[:,-1:]+j
            assert current[:,0].tolist()==[tok.eos_token_id if e else t[-1] for t,e in zip(tokens,ended,strict=True)]
            raw=model(input_ids=current,attention_mask=mask,position_ids=step_pos,
                      past_key_values=cache,cache_position=torch.tensor([idx],device=words.device),
                      use_cache=True,logits_to_keep=1,return_dict=True)
            assert raw.past_key_values is cache and cache.get_seq_length()==idx+1
            scores=raw.logits[:,-1,:].float()
            assert scores.shape==(n,152064) and scores.isfinite().all() and not scores.requires_grad
            val,best=scores.max(dim=1)
            other,second=scores.scatter(1,best[:,None],float("-inf")).max(dim=1)
            extra=torch.stack([best.float(),val,second.float(),other],dim=1).tolist()
            checks+=1
            for i,(code,u,alt,v) in enumerate(extra):
                if ended[i]:continue
                token=int(code)
                pairs[i].append([token,u,int(alt),v])
                tokens[i].append(token)
                ended[i]=token in EOS
            del raw,scores
            if all(ended):break
            current=words.new_tensor([[tok.eos_token_id if hit else x[-1]] for x,hit in zip(tokens,ended,strict=True)])
            # Ended rows are no longer read. Do not expose padding to a live sequence.
            mask=torch.cat([mask,mask.new_tensor([[int(not e)] for e in ended])],dim=1)
        del cache
    torch.cuda.empty_cache()
    for i,x in enumerate(batch):
        ids=tokens[i]
        assert len(ids)==len(pairs[i])+1 and (ended[i] or len(ids)==cfg["limit"])
        tr.append(out/"generated.jsonl",dict(i=x["i"],id=x["id"],arm=a,local=x["local"],model=key,
            first=len(prompts[i])-2,input=prompts[i],tokens=ids,pairs=pairs[i],end=ended[i],
            text=tok.decode(ids,skip_special_tokens=True)))
    return checked,checks


@torch.inference_mode()
def run():
    assert cfg["arm"]=="grow" and cfg["batch"]==4 and cfg["limit"]==24
    assert set(net.generation_config.eos_token_id)==set(EOS) and tok.eos_token_id==151645
    torch.use_deterministic_algorithms(True)
    items=read("inputs")
    assert len(items)==(4 if cfg["smoke"] else 128)
    net.eval()
    models=load_adapters()
    models["teacher"]=("snapshot",parent)
    steps=checked=segments=0
    for name,(adapter,path) in models.items():
        net.set_adapter(adapter)
        net.eval()
        net.requires_grad_(False)
        assert net.active_adapter==adapter and not any(v.requires_grad for v in net.parameters())
        verify_weights(adapter,path)
        for focus in (False,True):
            arms=(TEACH if focus else ("active",)) if name=="teacher" else (name,)
            for a in arms:
                seen=0
                for batch in chunks(items,focus):
                    p,q=predict(batch,a,name)
                    checked+=p
                    steps+=q
                    seen+=len(batch)
                    segments+=len(batch)
                    if cfg["smoke"] or seen%16<4 or focus:
                        print(a,focus,seen,segments,round(time.time()-start,1),flush=True)
                assert seen==sum(x["local"]==focus for x in items)
        verify_weights(adapter,path)
    net.set_adapter("default")
    warm.audit(net,parent,initial=True)
    net.requires_grad_(False)
    assert not any(t.grad is not None or t.requires_grad for t in net.parameters())
    (out/"done.json").write_text(json.dumps(dict(teacher=warm.validate(parent),n=len(items),segments=segments,
        steps=0,gradients=0,deterministic=True,seconds=time.time()-start,seed=42,peak=torch.cuda.max_memory_allocated(),
        models=cfg["models"],chunk=128,checked_heads=checked,cache_steps=steps),allow_nan=False),encoding="utf8")


if __name__=="__main__":run()
