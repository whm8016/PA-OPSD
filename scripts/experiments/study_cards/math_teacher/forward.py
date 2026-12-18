"""Frozen BF16 probe on BUPT. The worker has no optimizer, gold fields or judge API."""
from pathlib import Path
import sys
import time
import json
import traceback

from gpu import digest, snapshot, save, load, read, verify_base


def run(result, mode, base, adapter, batch):
    import torch
    import peft
    import transformers
    from safetensors.torch import load_file

    assert mode in ("pilot","rest") and batch==10
    meta = load("bind.json")
    assert meta["mode"]==mode and all(digest(x)==v for x,v in meta["files"].items())
    assert meta["teacher"]=={name:digest(adapter/name) for name in meta["teacher"]}
    verify_base(base,load("pin.json"))
    tasks = [json.loads(t) for t in read("tasks.jsonl").splitlines()]
    assert len(tasks)==(20 if mode=="pilot" else 560 if meta.get("quote") else 210)
    assert len({(x["i"],x["order"],x["arm"]) for x in tasks})==len(tasks)
    for j in range(0,len(tasks),5):
        block=tasks[j:j+5]
        assert len({(x["i"],x["order"]) for x in block})==1
        assert [x["arm"] for x in block]==meta["arms"]
        assert meta["arms"] in (["raw","guard","role","own","swap"],
                                ["repeat","unrelated","checked","personal","switched"],
                                ["raw","focus","quote","guided","donor"])
        assert bool(meta.get("quote"))==("quote" in meta["arms"])
    transformers.set_seed(1218)
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    tok=transformers.AutoTokenizer.from_pretrained(str(base),local_files_only=True)
    for x in tasks:
        assert set(x)=={"i","order","arm","prediction","public","prompt"}
        assert tok.apply_chat_template(x["public"],tokenize=True,add_generation_prompt=True)==x["prompt"]
    save(result/"samples.json",[{k:x[k] for k in ("i","order","arm","prediction")} for x in tasks])
    cfg=dict(stage=mode,seed=1218,steps=0,api=0,n=len(tasks),sha=digest("bind.json"),
             torch=torch.__version__,transformers=transformers.__version__,peft=peft.__version__,
             gpu=torch.cuda.get_device_name(),parent=meta["teacher"],base=load("pin.json"),
             batch=batch,bf16=True,max_new_tokens=192,do_sample=False,repetition_penalty=1.05,
             attention="sdpa",prompt_lengths=[len(x["prompt"]) for x in tasks])
    save(result/"config.json",cfg)
    print("token ids checked",len(tasks),flush=True)
    net=transformers.AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,
               dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa")
    net=peft.PeftModel.from_pretrained(net,str(adapter),local_files_only=True,is_trainable=False)
    net.requires_grad_(False)
    net.eval()
    assert not net.training and all(x.is_cuda and not x.requires_grad for x in net.parameters())
    params=load_file(str(adapter/"adapter_model.safetensors"))
    assert len(params)==392
    for name,v in net.named_parameters():
        if ".lora_" in name:
            assert torch.equal(v.detach().cpu(),params.pop(name.replace(".default.",".")))
    assert not params
    active=[m for m in net.modules() if hasattr(m,"lora_A") and "default" in m.lora_A]
    assert len(active)==196 and all(not m.disable_adapters and m.scaling["default"]==2 for m in active)
    before=snapshot(net)
    assert before==meta["tensor_sha"]
    versions={k:(p.data_ptr(),p._version) for k,p in net.named_parameters()}
    eos=net.generation_config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])
    assert 151645 in stops
    save(result/"freeze.json",dict(sha=before, tensors=392, modules=196, trainable=0, stop=sorted(stops)))
    print("loaded",before,flush=True)
    sent=0
    with (result/"responses.jsonl").open("x",encoding="utf8") as f:
        for offset in range(0,len(tasks),batch):
            part=tasks[offset:offset+batch]
            width=max(len(r["prompt"]) for r in part)
            assert width + 192 <= net.config.max_position_embeddings
            ids=torch.full((len(part),width),tok.eos_token_id,dtype=torch.long,device="cuda")
            mask=torch.zeros_like(ids)
            for j,r in enumerate(part):
                n=len(r["prompt"])
                ids[j,-n:]=ids.new_tensor(r["prompt"])
                mask[j,-n:]=1
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                seq=net.generate(input_ids=ids,attention_mask=mask,max_new_tokens=192,use_cache=True,
                    do_sample=False,pad_token_id=tok.eos_token_id,repetition_penalty=1.05)
            assert torch.equal(seq[:,:width],ids)
            for r,z in zip(part,seq[:,width:].tolist(),strict=True):
                z=z[:next((k+1 for k,a in enumerate(z) if a in stops),len(z))]
                row={k:r[k] for k in ("i","order","arm","prediction","prompt")}
                row.update(pad=width-len(r["prompt"]),tokens=z,content=tok.decode(z,skip_special_tokens=True),
                           ended=bool(z and z[-1] in stops),batch=offset//batch)
                print(json.dumps(row,ensure_ascii=False),file=f,flush=True)
                sent+=1
            assert versions=={k:(p.data_ptr(),p._version) for k,p in net.named_parameters() if p.grad is None}
            print("generated",sent,len(tasks),time.time(),torch.cuda.max_memory_allocated(),flush=True)
    assert sent==len(tasks) and before==snapshot(net)
    save(result/"done.json",dict(n=sent,api=0,steps=0,gradients=0,unchanged=True,before=before,after=snapshot(net),
        responses=digest(result/"responses.jsonl"),peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    result=Path("result")
    result.mkdir()
    start=time.time()
    save(result/"status.json",dict(status="running",start=start))
    try:
        run(result,sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]),10)
    except BaseException:
        save(result/"status.json",dict(status="failed",start=start,finish=time.time(),error=traceback.format_exc()))
        raise
    save(result/"status.json",dict(status="done",start=start,finish=time.time()))
