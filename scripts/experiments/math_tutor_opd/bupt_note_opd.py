"""Compare error-note self-distillation with the same frozen 7B gold-SFT tutor."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .benchmark import read, use_tutorrl_template, write
from .train import fixed_teacher, forward_kl, response_logits, snapshot


ARMS = ("sft", "public", "matched", "shuffled")
MARKER = "\nTeacher (maximum two sentences): <|im_end|>\n<|im_start|>assistant\n"


def render_teacher(public, note):
    if not public.endswith(MARKER) or "<|" in note:
        raise ValueError("unexpected role boundary")
    return public if not note else public[:-len(MARKER)] + "\nPrivate diagnostic note: " + note + MARKER


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def update_size(model, initial):
    cfg = model.peft_config["default"]
    current = get_peft_model_state_dict(model)
    squares = []
    for name, a in initial.items():
        if ".lora_A." in name:
            b = name.replace(".lora_A.", ".lora_B.")
            diff = current[b].float() @ current[name].float() - initial[b].float() @ a.float()
            squares.append(((cfg.lora_alpha/cfg.r) * diff).square().sum().item())
    assert squares and all(v > 0 for v in squares)
    return {"changed_layers":len(squares), "effective_change_l2":sum(squares)**0.5}


@torch.no_grad()
def generate_readout(model, tok, cases):
    result = []
    model.eval()
    for i in range(0,len(cases),2):
        batch = cases[i:i+2]
        text = [tok.apply_chat_template([{"role":"user","content":c["system_prompt"]}],
                tokenize=False,add_generation_prompt=True,enable_thinking=False) for c in batch]
        enc = tok(text,padding=True,add_special_tokens=False,return_tensors="pt").to("cuda")
        stop = batch[0]["stop"]
        assert all(c["stop"]==stop for c in batch)
        seq = model.generate(**enc,do_sample=False,max_new_tokens=80,stop_strings=stop,
                             tokenizer=tok,pad_token_id=tok.pad_token_id,use_cache=True)
        for c, tail in zip(batch,seq[:,enc.input_ids.shape[1]:],strict=True):
            raw=tok.decode(tail,skip_special_tokens=True)
            end=min((raw.index(s) for s in stop if s in raw),default=len(raw))
            result.append(dict(c,generated_teacher_utterance=raw[:end],raw_reply=raw))
    return result


def main(a):
    a.out.mkdir(parents=True,exist_ok=False)
    train, cases = read(a.train), read(a.cases)
    short = a.stage=="short"
    train_groups = {r["group"] for r in train}
    assert len(train_groups)==len(train)==32 and len({c["group"] for c in cases})==len(cases)==48
    assert train_groups.isdisjoint(c["group"] for c in cases)
    donors = {r["group"]:r for r in train}
    for r in train:
        d=donors[r["donor"]]
        assert d["group"]!=r["group"] and d["source"]==r["source"] and r["shuffled"]==d["reason"]!=r["reason"]
        assert "Private diagnostic note:" not in r["native_public"]
        render_teacher(r["native_public"],r["reason"])
    if short:
        train=train[:2]
        # The two wrong and two correct source labels are distinct in the fixed casepack.
        cases=[next(c for c in cases if c["dataset"]==k) for k in sorted({c["dataset"] for c in cases})]
        assert len(cases)==4 and len({r["source"] for r in train})==2
    write(a.out/"cases.json",cases)
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,padding_side="left")
    template=use_tutorrl_template(tok,a.model.parent/"tutorrl-7b-db2b934/tokenizer_config.json")
    set_seed(20261212)
    base=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,torch_dtype=torch.bfloat16).to("cuda")
    net=PeftModel.from_pretrained(base,a.anchor,is_trainable=True)
    net.load_adapter(a.anchor,"teacher",is_trainable=False)
    net.set_adapter("default")
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    # PEFT may load one adapter through BF16. Restore both in their final FP32 dtype.
    on_disk=load_file(str(a.anchor/"adapter_model.safetensors"),device="cpu")
    for adapter in ("default","teacher"):
        set_peft_model_state_dict(net,on_disk,adapter_name=adapter)
        actual=get_peft_model_state_dict(net,adapter_name=adapter)
        assert actual.keys()==on_disk.keys()
        assert all(actual[k].dtype==v.dtype and torch.equal(actual[k].cpu(),v) for k,v in on_disk.items())
    saved=copy.deepcopy(get_peft_model_state_dict(net))
    anchor=snapshot(net,lambda n:".default." in n)
    teacher_hash=snapshot(net,lambda n:".teacher." in n)
    base_hash=snapshot(net,lambda n:"lora_" not in n)
    params=[p for n,p in net.named_parameters() if ".default." in n and p.requires_grad]
    assert params and all(".default." in n and "lora_" in n for n,p in net.named_parameters() if p.requires_grad)
    cfg=dict(arms=list(ARMS),training_seed=20261212,stage=a.stage,anchor=anchor,teacher=teacher_hash,
             adapter_file_sha256=digest(a.anchor/"adapter_model.safetensors"),input_sha256=digest(a.out/"cases.json"),
             train_sha256=digest(a.train),code_sha256=digest(Path(__file__)),template_sha256=template,
             model=str(a.model),anchor_path=str(a.anchor),base_sha256=base_hash,learning_rate=2e-5,kl_weight=1,
             train_groups=[r["group"] for r in train],rollout_tokens=24,eval_tokens=80,optimizer="AdamW, weight_decay=0",
             anchor_tensors_exact_to_file=len(on_disk))
    write(a.out/"config.json",cfg)
    encode=lambda text:tok.encode(text,add_special_tokens=False)
    fixed=encode(train[0]["native_public"])
    fixed_tail=encode(train[0]["gold"])[:2]
    net.eval()
    with fixed_teacher(net):
        before=response_logits(net,fixed,fixed_tail).cpu()
    verification={}
    for arm in ARMS:
        folder=a.out/arm
        folder.mkdir()
        set_peft_model_state_dict(net,saved)
        assert snapshot(net,lambda n:".default." in n)==anchor
        opt=torch.optim.AdamW(params,lr=2e-5,weight_decay=0)
        logs=[]
        for i,r in enumerate(train):
            set_seed(20261212+i)
            public=encode(r["native_public"])
            note={"sft":"","public":"","matched":r["reason"],"shuffled":r["shuffled"]}[arm]
            privileged=encode(render_teacher(r["native_public"],note))
            ids=torch.tensor([public],device="cuda")
            net.eval()
            with torch.no_grad():
                seq=net.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=True,
                                 temperature=.8,top_p=1.,top_k=0,max_new_tokens=24,pad_token_id=tok.eos_token_id)
            tail=seq[0,len(public):].tolist()
            assert tail
            with fixed_teacher(net):
                target=response_logits(net,privileged,tail)
                public_target=response_logits(net,public,tail) if short and arm=="matched" else None
            net.train()
            opt.zero_grad(set_to_none=True)
            gold=encode(r["gold"])+[tok.eos_token_id]
            ce=torch.nn.functional.cross_entropy(response_logits(net,public,gold),torch.tensor(gold,device="cuda"))
            logits=response_logits(net,public,tail)
            kl=forward_kl(logits,target)
            gradient_delta=None
            if public_target is not None:
                grads=torch.autograd.grad(kl-forward_kl(logits,public_target),params,retain_graph=True)
                gradient_delta=torch.stack([g.float().norm() for g in grads]).norm().item()
                assert gradient_delta>0
            (ce if arm=="sft" else ce+kl).backward()
            grad=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
            assert grad>0 and not any(p.grad is not None for n,p in net.named_parameters() if ".teacher." in n)
            opt.step()
            logs.append(dict(group=r["group"],donor=r["donor"],rollout=tail,gold_tokens=len(gold),public_tokens=len(public),
                        teacher_tokens=len(privileged),public_sha256=hashlib.sha256(bytes(str(public),"ascii")).hexdigest(),
                        note=note,gold_ce=ce.item(),kl=kl.item(),grad=grad,note_gradient_delta=gradient_delta))
            write(folder/"steps.json",logs)
        end=snapshot(net,lambda n:".default." in n)
        assert end!=anchor and snapshot(net,lambda n:".teacher." in n)==teacher_hash
        net.save_pretrained(folder/"adapter",selected_adapters=["default"],save_embedding_layers=False)
        verification[arm]=dict(start=anchor,end=end,steps=len(logs),**update_size(net,saved))
        write(a.out/(arm+".json"),generate_readout(net,tok,cases))
    first=[read(a.out/arm/"steps.json")[0] for arm in ARMS]
    assert all(r["rollout"]==first[0]["rollout"] and r["gold_ce"]==first[0]["gold_ce"] for r in first)
    with fixed_teacher(net):
        after=response_logits(net,fixed,fixed_tail).cpu()
    assert torch.equal(before,after) and base_hash==snapshot(net,lambda n:"lora_" not in n)
    write(a.out/"verification.json",dict(arms=verification,teacher_sha256=teacher_hash,base_sha256=base_hash,
          frozen_probe_max_abs=float((before-after).abs().max()),max_gpu_bytes=torch.cuda.max_memory_allocated()))
    write(a.out/"status.json",dict(state="complete",n=len(cases),external_calls=0))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for n in ("model","anchor","train","cases","out"):
        parser.add_argument("--"+n,required=True,type=Path)
    parser.add_argument("--stage",required=True,choices=("short","formal"))
    args=parser.parse_args()
    if args.out.exists():parser.error("output already exists")
    try:
        main(args)
    except BaseException as exc:
        if args.out.is_dir():write(args.out/"status.json",dict(state="failed",error=repr(exc)))
        raise
