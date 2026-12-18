"""Zero-update inference. Keep the original four-person generation routine."""
import argparse
import contextlib
from pathlib import Path
import torch
from transformers import AutoTokenizer
from safetensors.torch import load_file
from ..grounded_opd.order_readout import emit
from ..plan_a.train import check, data, op
from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
from . import input as make


def run(args):
    arm=args.arm
    small=args.mode=="smoke"
    cfg=data.read_json(Path("inputs/cfg.json"))
    dev=Path("inputs/dev.jsonl")
    assert data.digest(dev)==cfg["dev"]
    panel=data.read_jsonl(dev)
    qs=make.unique(panel)
    assert len(qs)==92 and len(panel)==140
    revision=op.verified_base(Path("pin"),args.model)["base_revision"]
    assert revision=="a09a35458c702b33eeacc393d103063234e8bc28"
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=op.baseline.new_student(args.model)
    reduce_mlp_peak(model,training_only=True)
    solver=arm=="plan"
    settings=dict(base=revision,arm=arm,dev=cfg["dev"],entry=data.digest(Path(__file__)),
        maker=data.digest(Path(make.__file__)),batch=4,greedy=True,limit=192,updates=0)
    if solver:
        ctx=model.disable_adapter()
        rows=qs
    else:
        ctx=contextlib.nullcontext()
        anchor=Path("..")/cfg["paths"][arm]
        path=anchor/"adapter"
        old=anchor/"generate/responses.jsonl"
        h=data.digest(path/"adapter_model.safetensors")
        assert h==cfg["hashes"][arm]==data.read_json(anchor/"generate/config.json")["adapter_sha256"]
        settings.update(adapter=h,config=data.digest(path/"adapter_config.json"),source=data.digest(old))
        model.load_adapter(str(path),adapter_name="test")
        model.set_adapter("test")
        weights=load_file(str(path/"adapter_model.safetensors"))
        for k,t in model.named_parameters():
            if ".test." in k:
                check(torch.equal(t.cpu(),weights.pop(k.replace(".test.", "."))),"loaded")
        check(not weights and model.active_adapter=="test","wrong adapter")
        prior=data.read_jsonl(old)
        for x,z in zip(panel,prior,strict=True):
            check(x["id"]==z["id"] and x["prediction"]==z["prediction"] and op.ids(tok,x["public"])==z["prompt"],"old prompt")
        notes=None
        if not arm.startswith("blank"):
            src=Path("plan/responses.jsonl")
            settings["notes"]=data.digest(src)
            assert data.read_json(Path("plan/verified_remote.json"))["sha256"]==settings["notes"]
            notes={}
            for q,r in zip(qs,data.read_jsonl(src),strict=True):
                assert q["id"]==r["id"] and op.ids(tok,q["public"])==r["prompt"]
                notes[q["id"]]=r["content"]
        rows=[make.augment(x,notes) for x in panel]
    if not small:
        probe=data.read_json(Path(arm+"_smoke/verified_remote.json"))
        check(probe["cfg"]==settings and probe["n"]==4 and not probe["empty"],"short")
    dest=Path(arm+("_smoke" if small else ""))
    dest.mkdir()
    data.write_json(dest/"config.json",settings)
    model.requires_grad_(False)
    model.eval()
    with ctx:
        check(not any(p.requires_grad for p in model.parameters()),"freeze")
        if solver:
            mods=[m for m in model.modules() if hasattr(m,"lora_A")]
            check(len(mods)==196 and all(m.disable_adapters for m in mods),"LoRA still enabled")
        if small and not solver:
            assert emit(model,tok,panel[:4],dest/"original.jsonl")==prior[:4]
        responses=emit(model,tok,rows[:4] if small else rows,dest/"responses.jsonl")
        if not small:
            assert responses[:4]==data.read_jsonl(Path(arm+"_smoke/responses.jsonl"))
        data.write_json(dest/"verified_remote.json",dict(cfg=settings,n=len(responses),base_only=solver,
            original_equal=4 if small and not solver else 0,empty=sum(not r["content"] for r in responses),
            sha256=data.digest(dest/"responses.jsonl")))


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument("--arm",required=True)
    p.add_argument("--mode",choices=["smoke","formal"],required=True)
    p.add_argument("--model",type=Path,required=True)
    run(p.parse_args())
