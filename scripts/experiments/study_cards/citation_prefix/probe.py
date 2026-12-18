"""Causal prefix probe. No teacher, gradients, generation or grading."""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from scripts.experiments.study_cards.plan_a.train import check, data, op


def verify_adapter(net, arm, folder):
    check(not net.training and net.active_adapter == arm, "active arm")
    saved = load_file(str(folder / "adapter_model.safetensors"))
    check(len(saved) == 392, "adapter size")
    for name, param in net.named_parameters():
        check(not param.requires_grad and param.grad is None, "not frozen")
        key = "." + arm + "."
        if key in name:
            check(
                torch.equal(param.cpu(), saved.pop(name.replace(key, "."))),
                "bad tensor",
            )
    check(not saved, "unverified weights")



@torch.inference_mode()
def run(mode):
    assert __debug__ and mode in ("smoke", "full")
    cfg = data.read_json(Path("tree_config.json"))
    assert cfg["updates"] == 0 and list(cfg["arms"]) == ["teacher","evidence"]
    for k,v in cfg["hashes"].items():
        check(data.digest(Path(k))==v, k)
    rows=data.read_jsonl(Path("tree_inputs.jsonl"))
    alphabet=data.read_json(Path("tree_alphabet.json"))
    assert len(rows)==95 and all(r["index"]==i for i,r in enumerate(rows))
    assert sum(len(r["nodes"]) for r in rows)==840
    base=Path.home()/"opsd-bupt/models/qwen2.5-7b-instruct-a09a354"
    check(op.verified_base(Path("pin"),base)["base_revision"]==cfg["base"],"base")
    if mode=="full":
        rec=data.read_json(Path("tree_smoke/receipt.json"))
        check(rec["items"]==8 and rec["config"]==cfg,"smoke")
    out=Path("tree_"+mode)
    out.mkdir()
    if mode=="smoke":
        rows=rows[:4]
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    vocab=tok.get_vocab()
    digits=alphabet["digits"]
    closers=alphabet["closers"]
    assert [vocab[str(i)] for i in range(10)]==digits and len(digits)==10
    assert closers==sorted(v for t,v in vocab.items() if t.startswith("]"))
    assert {v for t,v in vocab.items() if t and t[0] in "0123456789"}==set(digits)
    net=op.baseline.new_student(base)
    n=nodes=0
    with (out/"measurements.jsonl").open("x",encoding="utf8") as fo:
        for arm,src in cfg["arms"].items():
            folder=Path(src["path"])
            check(data.digest(folder/"adapter_model.safetensors")==src["sha"],"adapter")
            check(data.digest(folder/"adapter_config.json")==src["meta"],"adapter settings")
            net.load_adapter(str(folder),adapter_name=arm,is_trainable=False)
            net.set_adapter(arm)
            net.requires_grad_(False)
            net.eval()
            verify_adapter(net,arm,folder)
            for item in rows:
                values=[]
                assert len(item["views"])==2 and item["nodes"][0]==[]
                for view in item["views"]:
                    logs=[]
                    for suffix in item["nodes"]:
                        assert set(suffix)<=set(digits)
                        p=view+suffix
                        z=op.logits(net,p,[tok.eos_token_id])[0].float()
                        check(not z.requires_grad and torch.isfinite(z).all(),"node")
                        if item["index"]<4:
                            # Check the actual last logit with a different dummy target.
                            assert torch.equal(z,op.logits(net,p,[digits[0]])[0].float())
                        lp=z.log_softmax(0)
                        outrow=torch.cat([lp[digits],lp[closers].logsumexp(0).view(1)])
                        if item["index"]<4:
                            y=z.double().softmax(0)
                            alt=torch.cat([y[digits],y[closers].sum().view(1)]).log()
                            check((outrow.double()-alt).abs().max().item()<2e-5,"normalization")
                        logs.append(outrow.tolist())
                        nodes+=1
                    values.append(logs)
                print(json.dumps(dict(index=item["index"],arm=arm,logs=values),allow_nan=False),file=fo,flush=True)
                n+=1
                if n%10==0: print(n,nodes,flush=True)
            verify_adapter(net,arm,folder)
    data.write_json(out/"receipt.json",dict(config=cfg,mode=mode,updates=0,items=n,nodes=nodes,generated=0,
        output=data.digest(out/"measurements.jsonl")))


if __name__=="__main__":
    run(sys.argv[1])
