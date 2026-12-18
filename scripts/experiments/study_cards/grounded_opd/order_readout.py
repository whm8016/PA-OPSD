"""Zero-update public-input probe using exactly the deployed generation routine."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer
from ..plan_a.train import check, data, op, generate
from .order import swap
from scripts.experiments.action_distillation.mlp import reduce_mlp_peak


def emit(model, tok, rows, path):
    with torch.inference_mode(), path.open("x", encoding="utf8") as f:
        for i in range(0, len(rows), 4):
            batch=rows[i:i+4]
            prompts=[op.ids(tok,r["public"]) for r in batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out=generate(model,prompts,tok)
            for r,p,s in zip(batch,prompts,out,strict=True):
                print(json.dumps(dict(id=r["id"],prediction=r["prediction"],prompt=p,tokens=s,
                    content=tok.decode(s,skip_special_tokens=True)),ensure_ascii=False),file=f,flush=True)
            print(path,i+len(batch),flush=True)
    return data.read_jsonl(path)


def run(args):
    cfg=data.read_json(Path("inputs/cfg.json"))
    check(data.digest(Path("inputs/dev.jsonl"))==cfg["dev"],"input")
    dev=data.read_jsonl(Path("inputs/dev.jsonl"))
    swapped,meta=zip(*(swap(d) for d in dev))
    check(len(dev)==140 and sum(bool(m) for m in meta)==110,"coverage")
    anchor=Path("../"+cfg["run"])/args.arm
    path=anchor/"adapter"
    old=anchor/"generate/responses.jsonl"
    revision=op.verified_base(Path("pin"),args.model)["base_revision"]
    h=data.digest(path/"adapter_model.safetensors")
    check(revision=="a09a35458c702b33eeacc393d103063234e8bc28","revision")
    check(h==data.read_json(anchor/"generate/config.json")["adapter_sha256"],"adapter")
    settings=dict(base=revision,adapter=h,config=data.digest(path/"adapter_config.json"),
        arm=args.arm,dev=cfg["dev"],source=data.digest(old),entry=data.digest(Path(__file__)),
        batch=4,greedy=True,limit=192,updates=0)
    if args.mode=="formal":
        probe=data.read_json(Path(args.arm+"_smoke/verified_remote.json"))
        check(probe["cfg"]==settings and probe["original_equal"]==4,"short")
    dest=Path(args.arm+("_smoke" if args.mode=="smoke" else ""))
    dest.mkdir()
    data.write_json(dest/"config.json",settings)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=op.baseline.new_student(args.model)
    reduce_mlp_peak(model,training_only=True)
    model.load_adapter(str(path),adapter_name="test")
    model.set_adapter("test")
    model.requires_grad_(False)
    model.eval()
    check(not any(p.requires_grad for p in model.parameters()) and model.active_adapter=="test","freeze")
    from safetensors.torch import load_file
    weights=load_file(str(path/"adapter_model.safetensors"))
    for k,t in model.named_parameters():
        if ".test." in k:
            check(torch.equal(t.cpu(),weights.pop(k.replace(".test.", "."))),"loaded")
    check(not weights,"missing")
    prior=data.read_jsonl(old)
    check(len(prior)==len(dev)==140,"prior")
    for x,y,z in zip(dev,swapped,prior,strict=True):
        check(x["id"]==z["id"] and x["prediction"]==z["prediction"] and op.ids(tok,x["public"])==z["prompt"],"old prompt")
        check(len(op.ids(tok,y["public"]))==len(z["prompt"]),"different lengths")
    if args.mode=="smoke":
        original=emit(model,tok,dev[:4],dest/"original.jsonl")
        check(original==prior[:4],"reload divergence")
        swapped=swapped[:4]
    outputs=emit(model,tok,swapped,dest/"responses.jsonl")
    n=sum(outputs[i]==prior[i] for i in range(len(outputs)) if not meta[i])
    if args.mode=="formal":
        check(outputs[:4]==data.read_jsonl(Path(args.arm+"_smoke/responses.jsonl")),"smoke mismatch")
    data.write_json(dest/"verified_remote.json",dict(cfg=settings,n=len(outputs),
        original_equal=4 if args.mode=="smoke" else n,empty=sum(not r["content"] for r in outputs)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--arm", choices=["joint314","sft314"],required=True)
    p.add_argument("--mode",choices=["smoke","formal"],required=True)
    p.add_argument("--model",type=Path,required=True)
    run(p.parse_args())
