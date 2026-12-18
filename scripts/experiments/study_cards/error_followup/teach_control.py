"""Run in the project BUPT environment. Reuse the exact deployed BF16 inference code."""
import hashlib,json,sys,tarfile,traceback
from pathlib import Path

def sha(p):
    with Path(p).open("rb") as src:return hashlib.file_digest(src,"sha256").hexdigest()
def write(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")
def read(p):return json.loads(Path(p).read_text("utf8"))
out=Path("result")
def controlled(model,tok,op,rows,path,pre):
    import torch
    prefix=tok.encode(pre,add_special_tokens=False)
    assert len(prefix)==5
    eos=model.generation_config.eos_token_id
    stops={eos} if isinstance(eos,int) else set(eos or [tok.eos_token_id])
    result=[]
    with torch.inference_mode(),path.open("x",encoding="utf8") as f:
        for i in range(0,len(rows),4):
            group=rows[i:i+4]
            p=[op.ids(tok,r["public"]) for r in group]
            n=max(map(len,p))+len(prefix)
            assert n+187<=32768
            dev=next(model.parameters()).device
            inputs=torch.full((len(group),n),tok.eos_token_id,dtype=torch.long,device=dev)
            mask=torch.zeros_like(inputs)
            for j,q in enumerate(p):
                t=q+prefix
                inputs[j,-len(t):]=torch.tensor(t,device=dev)
                mask[j,-len(t):]=1
            with torch.autocast("cuda",dtype=torch.bfloat16):
                seq=model.generate(inputs,attention_mask=mask,max_new_tokens=187,do_sample=False,
                                   pad_token_id=tok.eos_token_id,use_cache=True)
            assert torch.equal(seq[:,:n],inputs)
            for a,q,t in zip(group,p,seq[:,n:].tolist(),strict=True):
                end=next((j+1 for j,x in enumerate(t) if x in stops),len(t))
                tokens=prefix+t[:end]
                row=dict(id=a["id"],prediction=a["prediction"],prompt=q,prefix=prefix,generated=t[:end],
                         tokens=tokens,content=tok.decode(tokens,skip_special_tokens=True))
                print(json.dumps(row,ensure_ascii=False),file=f,flush=True)
                result.append(row)
            print(path,len(result),flush=True)
    return result
def work():
    spec=read("spec.json")
    s=spec["fixed"]
    assert all(sha(p)==v for p,v in s["files"].items())
    assert (s["updates"],s["api"],s["batch"],s["limit"],s["greedy"])==(0,0,4,192,True)
    small=spec["mode"]=="smoke"
    with tarfile.open("old.tgz") as t:
        for m in t.getmembers():
            if m.name.endswith(".py") or m.name=="pin/base_verification.json":
                assert m.isfile() and not Path(m.name).is_absolute() and ".." not in Path(m.name).parts
                p=Path(m.name);p.parent.mkdir(exist_ok=True,parents=True)
                with p.open("xb") as fp:fp.write(t.extractfile(m).read())
    assert read("pin/base_verification.json")["verified"]==s["base"]
    from scripts.experiments.study_cards.grounded_opd.order_readout import emit
    from scripts.experiments.study_cards.plan_a.train import data,op
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    from transformers import AutoTokenizer
    import torch
    from safetensors.torch import load_file
    import transformers,peft
    torch.manual_seed(s["seed"])
    base=Path(sys.argv[1])
    baseid=op.verified_base(Path("pin"),base)["base_revision"]
    assert baseid=="a09a35458c702b33eeacc393d103063234e8bc28"
    anchor=Path.home()/"opsd-bupt/runs/grounded_opd_bupt_20261215_r1/uniform"
    weight=anchor/"adapter/adapter_model.safetensors"
    old=anchor/"generate/responses.jsonl"
    assert sha(weight)==s["adapter"]==read(anchor/"generate/config.json")["adapter_sha256"]
    assert sha(weight.parent/"adapter_config.json")==s["cfg"] and sha(old)==s["old"]
    prior=data.read_jsonl(old);panel=data.read_jsonl(Path("dev.jsonl"))
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    for a,b in zip(panel,prior,strict=True):
        assert a["id"]==b["id"] and a["prediction"]==b["prediction"] and op.ids(tok,a["public"])==b["prompt"]
    model=op.baseline.new_student(base)
    reduce_mlp_peak(model,training_only=True)
    model.load_adapter(str(weight.parent),adapter_name="test")
    model.set_adapter("test")
    weights=load_file(str(weight));n=len(weights)
    for k,t in model.named_parameters():
        if ".test." in k:assert torch.equal(t.cpu(),weights.pop(k.replace(".test.", ".")))
    assert n>0 and not weights and model.active_adapter=="test"
    model.requires_grad_(False);model.eval()
    assert not any(p.requires_grad for p in model.parameters())
    write(out/"config.json",dict(revision=baseid,adapter=s["adapter"],loaded=n,spec=sha("spec.json"),
                gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__,
                peft=peft.__version__,updates=0,api=0,training=model.training))
    counts={}
    if small:
        replay=emit(model,tok,panel[:4],out/"replay.jsonl")
        assert replay==prior[:4]
        counts["replay"]=4
    for arm in (["pilot_ask","pilot_hint","dev_ask","dev_hint"] if small else ["dev_ask","dev_hint"]):
        rs=data.read_jsonl(Path(arm+".jsonl"))
        if small and arm.startswith("dev"):rs=rs[:4]
        assert all(set(a)=={"id","public","prediction"} for a in rs)
        res=controlled(model,tok,op,rs,out/(arm+".jsonl"),s["prefix"][arm.split("_")[-1]])
        if not small:assert res[:4]==data.read_jsonl(Path("probe_"+arm.split("_")[-1]+".jsonl"))
        counts[arm]=len(res)
    write(out/"done.json",dict(counts=counts,api=0,updates=0,peak=torch.cuda.max_memory_allocated()))
if __name__=="__main__":
    assert __debug__
    out.mkdir()
    try:work()
    except Exception:
        (out/"error.log").write_text(traceback.format_exc())
        raise
