"""Standalone zero-update conditional forward KL on the observed student prefixes."""
from pathlib import Path
import json
import time
import sys
import traceback
from gpu import digest,verify_base,save,load,read,snapshot

def rows(p):
    return [json.loads(z) for z in read(p).splitlines()]

def compare(logits,y):
    """At position j, predict draft token j from the prompt and draft[:j]."""
    import torch
    out=[]
    for i in range(0,len(y),16):
        logp=logits[:,i:i+16,:].float().log_softmax(-1)
        prob=logp.exp()
        gold=y[i:i+16]
        top=logp.argmax(-1)
        s=logp[:1]
        pairs=[(1,0),(2,0),(3,0),(2,1),(2,3)]
        data=[]
        for teacher,student in pairs:
            # Forward KL, full vocabulary, temperature 1. No top-k, smoothing or sampling penalties.
            kl=(prob[teacher]*(logp[teacher]-logp[student])).sum(-1)
            distance=(prob[student]-prob[teacher]).norm(dim=-1)
            assert torch.isfinite(kl).all() and kl.min()>-2e-5
            data.extend([kl,distance])
        values=logp.gather(-1,gold.view(1,-1,1).expand(4,-1,1)).squeeze(-1)
        out.extend(torch.cat([top.float(),values,torch.stack(data)]).T.cpu().tolist())
    return out

def run(out,base,labels):
    import torch
    import transformers,peft
    from safetensors.torch import load_file
    assert __debug__ and torch.cuda.device_count()==1
    info=load("inputs.json")
    assert all(digest(f)==v for f,v in info["files"].items())
    assert digest("gpu.py")==info["worker"]
    verify_base(base,load("pin.json"))
    examples=[]
    for label,mode in zip(labels,("pilot","rest"),strict=True):
        root=Path(label)
        done=load(root/"done.json")
        assert done["input"]==digest("inputs.json") and done["unchanged"] and done["steps"]==0
        assert digest(root/"responses.jsonl")==done["response_sha"]
        assert load(root/"config.json")["stage"]==mode
        inputs=rows(mode+".jsonl")
        for x,r in zip(inputs,rows(root/"responses.jsonl"),strict=True):
            assert all(x[k]==r[k] for k in ("i","order","arm","prompt","prediction"))
            examples.append(r)
    assert len(examples)==184
    manifest=[dict(i=r["i"],order=r["order"],source="raw",n=len(r["tokens"])) for r in examples[::4]]
    assert len({(r["i"],r["order"]) for r in manifest})==46
    save(out/"samples.json",manifest)
    cfg=dict(steps=0,api=0,temperature=1,probe="unwarped forward KL",seed=1218,worker=digest(__file__),
        input=digest("inputs.json"),runs=labels,torch=torch.__version__,peft=peft.__version__,transformers=transformers.__version__,
        device=torch.cuda.get_device_name(),parent=digest("adapter_model.safetensors"),base=load("pin.json"),
        columns=["argmax_"+x for x in ("raw","math","own","swap")]+["draft_logp_"+x for x in ("raw","math","own","swap")]+
            [x+"_"+k for x in ("math_raw","own_raw","swap_raw","own_math","own_swap") for k in ("kl","logit_distance")])
    save(out/"config.json",cfg)
    transformers.set_seed(1218)
    b=transformers.AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,dtype=torch.bfloat16,
                                                        device_map={"":0},attn_implementation="sdpa")
    net=peft.PeftModel.from_pretrained(b,".",local_files_only=True,is_trainable=False)
    net.eval()
    net.requires_grad_(False)
    initial=snapshot(net)
    assert initial==load(Path(labels[0])/"freeze.json")["sha"]==load(Path(labels[1])/"freeze.json")["sha"]
    state=load_file("adapter_model.safetensors")
    for name,p in net.named_parameters():
        if ".lora_" in name:assert torch.equal(p.detach().cpu(),state.pop(name.replace(".default.",".")))
    assert not state
    versions={k:(p.data_ptr(),p._version) for k,p in net.named_parameters()}
    total=0
    with (out/"tokens.jsonl").open("x",encoding="utf8") as log,torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        for i in range(0,len(examples),4):
            block=examples[i:i+4]
            r=block[0]
            assert [v["arm"] for v in block]==["raw","math","own","swap"]
            assert len({(v["i"],v["order"]) for v in block})==1
            draft=r["tokens"]
            n=len(draft)
            assert 0<n<=192
            seq=[v["prompt"]+draft[:-1] for v in block]
            width=max(map(len,seq))
            ids=torch.full((4,width),151643,dtype=torch.long,device="cuda")
            mask=torch.zeros_like(ids)
            for j,s in enumerate(seq):
                ids[j,-len(s):]=ids.new_tensor(s)
                mask[j,-len(s):]=1
                assert width-n==width-len(s)+len(block[j]["prompt"])-1
                assert ids[j,width-n+1:].tolist()==draft[:-1]
            pos=(mask.cumsum(dim=1)-1).clamp_min(0)
            logits=net(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False,logits_to_keep=n).logits
            assert logits.shape[:2]==(4,n)
            # Check one standalone prefix on the first learner and on the first follow-up batch.
            audit=[]
            if i in (0,16):
                for t in (0,n//2,n-1):
                    cut=torch.tensor([r["prompt"]+draft[:t]],device="cuda")
                    ref=net(input_ids=cut,use_cache=False,logits_to_keep=1).logits[0,0].float()
                    here=logits[0,t].float()
                    cos=float(torch.nn.functional.cosine_similarity(here,ref,dim=0))
                    assert cos>.995
                    audit.append(dict(t=t,cos=cos,standalone=int(ref.argmax()),batched=int(here.argmax())))
            values=compare(logits,ids.new_tensor(draft))
            assert len(values)==n
            if block[2]["prompt"]==block[3]["prompt"]:
                assert max(abs(v[-2]) for v in values)<1e-5
            rec=dict(i=r["i"],order=r["order"],ended=r["ended"],tokens=draft,prompt_lengths=[len(x["prompt"]) for x in block],
                     logits_start=width-n,width=width,values=values,shift=audit)
            print(json.dumps(rec),file=log,flush=True)
            total+=n
            del logits
            if i%16==0:print("REPLAY",i//4+1,total,time.time(),flush=True)
    assert versions=={k:(p.data_ptr(),p._version) for k,p in net.named_parameters() if not p.requires_grad and p.grad is None}
    assert snapshot(net)==initial
    save(out/"done.json",dict(n=len(manifest),tokens=total,sha=digest(out/"tokens.jsonl"),frozen=initial,steps=0,
        api=0,peak=torch.cuda.max_memory_allocated()))

if __name__=="__main__":
    folder=Path(sys.argv[1])
    folder.mkdir()
    started=time.time()
    save(folder/"status.json",dict(status="running",start=started))
    try:run(folder,Path(sys.argv[2]),sys.argv[3:])
    except BaseException:
        save(folder/"status.json",dict(status="failed",start=started,finish=time.time(),trace=traceback.format_exc()))
        raise
    save(folder/"status.json",dict(status="done",start=started,finish=time.time()))
