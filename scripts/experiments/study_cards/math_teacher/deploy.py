"""A fixed greedy readout of the adapter using only public messages."""
from pathlib import Path
import re
import torch
from safetensors.torch import load_file
from gpu_shared import signature,parameters,digest,append

@torch.no_grad()
def assign(net,spec):
    # All trials in this experiment are siblings in the same per-experiment root.
    assert re.fullmatch("[a-z0-9_]+",spec["trial"]) and re.fullmatch("[a-z0-9_]+",spec["key"])
    path=Path("..")/spec["trial"]/"result"/spec["key"]
    assert all(digest(path/f)==v for f,v in spec["files"].items())
    state=load_file(str(path/"adapter_model.safetensors"))
    assert len(state)==392
    for k,p in parameters(net,"default").items():
        p.copy_(state.pop(k.replace(".default.",".")))
    assert not state and signature(net)==spec["weights"]

@torch.no_grad()
def generate(net,tok,items,cfg,label,file,batch=8):
    net.eval()
    assert net.active_adapter=="default"
    stop=set(cfg["stops"])
    for offset in range(0,len(items),batch):
        group=items[offset:offset+batch]
        width=max(len(r["prompt"]) for r in group)
        assert width+192<=net.config.max_position_embeddings
        ids=torch.full((len(group),width),tok.eos_token_id,dtype=torch.long,device="cuda")
        mask=torch.zeros_like(ids)
        for j,r in enumerate(group):
            assert "备课" not in str(r["public"])
            assert tok.apply_chat_template(r["public"],tokenize=True,add_generation_prompt=True)==r["prompt"]
            n=len(r["prompt"])
            ids[j,-n:]=ids.new_tensor(r["prompt"])
            mask[j,-n:]=1
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
            seq=net.generate(input_ids=ids,attention_mask=mask,max_new_tokens=192,use_cache=True,
                   do_sample=False,repetition_penalty=1.05,pad_token_id=tok.eos_token_id)
        assert torch.equal(seq[:,:width],ids)
        for r,z in zip(group,seq[:,width:].tolist(),strict=True):
            z=z[:next((i+1 for i,t in enumerate(z) if t in stop),len(z))]
            append(file,dict(label=label,i=r["i"],q=r["q"],prediction=r["prediction"],prompt=r["prompt"],
                 tokens=z,ended=bool(z and z[-1] in stop),content=tok.decode(z,skip_special_tokens=True),
                 pad=width-len(r["prompt"]),batch=offset//batch))
        print("read",label,offset+len(group),time_label(),flush=True)
def time_label():
    import time
    return round(time.time())
