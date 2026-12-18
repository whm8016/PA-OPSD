"""Run in the project BUPT environment. Reuse the exact deployed BF16 inference code."""
import hashlib,json,sys,tarfile,traceback
from pathlib import Path

def sha(p):
    with Path(p).open("rb") as src:return hashlib.file_digest(src,"sha256").hexdigest()
def write(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")
def read(p):return json.loads(Path(p).read_text("utf8"))
out=Path("result")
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
        res=emit(model,tok,rs,out/(arm+".jsonl"))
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
