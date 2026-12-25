"""Three blinded conditions on one and the same local machine, with chunked prompt KV filling."""
from boot import torch,tr,net,tok,params,warm,read,cfg,space,parent,start,json,time,transformers,out,dtype

@torch.inference_mode()
def generate(lines,name):
    net.eval()
    pad=tok.eos_token_id
    assert pad==151645 and set(net.generation_config.eos_token_id)=={151645,151643}
    count=cfg["batch"]
    for off in range(0,len(lines),count):
        batch=lines[off:off+count]
        ps=[tr.op.ids(tok,x["public"]) for x in batch]
        width=max(map(len,ps))
        assert width+192<=32768
        free,commit=space()
        assert free>=2*2**30 and commit>=4*2**30,(free,commit)
        x=torch.full((len(ps),width),pad,dtype=torch.long,device="cuda")
        mask=torch.zeros_like(x)
        for j,q in enumerate(ps):
            x[j,-len(q):]=x.new_tensor(q)
            mask[j,-len(q):]=1
        pos=(mask.cumsum(-1)-1).masked_fill(mask==0,1)
        with torch.autocast("cuda",dtype=dtype):
            cache=transformers.DynamicCache(config=net.config)
            for lo in range(0,width-1,128):
                stop=min(width-1,lo+128)
                net.get_base_model().model(input_ids=x[:,lo:stop],attention_mask=mask[:,:stop],position_ids=pos[:,lo:stop],
                    past_key_values=cache,cache_position=torch.arange(lo,stop,device=x.device),use_cache=True)
                assert cache.get_seq_length()==stop
            torch.cuda.empty_cache()
            first=[]
            def confirm(module,args,kw):
                if not first:
                    assert torch.equal(kw["input_ids"],x[:,-1:])
                    assert torch.equal(kw["position_ids"],pos[:,-1:])
                    assert torch.equal(kw["attention_mask"],mask)
                    first.append(kw["past_key_values"].get_seq_length())
            hook=net.get_base_model().register_forward_pre_hook(confirm,with_kwargs=True)
            ids=net.generate(x,attention_mask=mask,max_new_tokens=192,do_sample=False,pad_token_id=pad,use_cache=True,
                             past_key_values=cache)
            hook.remove()
            assert first==[width-1] and torch.equal(ids[:,:width],x)
            del cache
            torch.cuda.empty_cache()
        for item,pr,tokens in zip(batch,ps,ids[:,width:].tolist(),strict=True):
            end=next((i+1 for i,t in enumerate(tokens) if t in (151643,151645)),len(tokens))
            seq=tokens[:end]
            assert len(seq)<=192
            tr.append(out/(name+".jsonl"),dict(id=item["id"],prediction=item["prediction"],prompt=pr,tokens=seq,
                         content=tok.decode(seq,skip_special_tokens=True)))
        print(name,off+len(batch),round(time.time()-start,2),torch.cuda.mem_get_info(),flush=True)

assert cfg["arm"]=="experience"
torch.use_deterministic_algorithms(True)
net.requires_grad_(False)
assert not any(t.requires_grad for t in net.parameters())
for key in ("public","generic","lesson"):
    data=read(key)
    assert len(data)==(4 if cfg["smoke"] else 128)
    generate(data,key)
assert not any(t.grad is not None for t in net.parameters())
net.set_adapter("default")
warm.audit(net,parent,initial=True)
(out/"done.json").write_text(json.dumps(dict(teacher=warm.validate(parent),steps=0,seed=42,
   torch=torch.__version__,params=len(params),arm=cfg["arm"],smoke=cfg["smoke"],seconds=time.time()-start,
   peak=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name(),gradients=0,deterministic=True),
   allow_nan=False),encoding="utf8")
