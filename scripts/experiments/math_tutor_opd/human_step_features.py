"""Extract frozen Skywork step representations, keeping reference solutions on the teacher side."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM, Qwen2Model

from .benchmark import read, write


REV = "98d69606595eedbdbbbf0a7d28efdcd462ba6a67"
PIN = "719b56b17447405e0f10e6c0360a581cf4ffa9c1"
WEIGHT = "c1de1109b83e4835855daf766ae4281bd1be38a0a4fd165820b5a3a1498d3ceb"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def length_matched_donors(solutions, tokenizer):
    keys = sorted(solutions, key=lambda k: (len(tokenizer.encode(solutions[k])), k))
    if len(keys) < 2:
        raise ValueError("at least two training questions required")
    donors = {}
    i = 0
    while i < len(keys):
        size = 3 if len(keys)-i == 3 else 2
        block = keys[i:i+size]
        donors.update(zip(block, block[1:]+block[:1], strict=True))
        i += size
    assert set(donors)==set(donors.values()) and all(k!=v for k,v in donors.items())
    return donors


class Reader:
    def __init__(self, repo):
        assert subprocess.check_output(["git","-C",repo,"rev-parse","HEAD"],text=True).strip()==PIN
        subprocess.run(["git","-C",repo,"diff","--quiet","HEAD","--","model_utils"],check=True)
        sys.path.insert(0,str(repo.resolve()))
        from model_utils.io_utils import prepare_input,prepare_batch_input_for_model
        from model_utils.prm_model import PRM_MODEL
        self.prepare,self.batch=prepare_input,prepare_batch_input_for_model
        model_dir=Path.home()/".cache/huggingface/hub/models--Skywork--Skywork-o1-Open-PRM-Qwen-2.5-1.5B/snapshots"/REV
        self.tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
        weights=model_dir/"pytorch_model.bin"
        if not weights.is_file():
            weights=Path.home()/".cache/opsd-public-models"/("skywork-prm-"+REV)/"pytorch_model.bin"
        assert sha(weights)==WEIGHT
        state=torch.load(weights,map_location="cpu",mmap=True,weights_only=True)
        cfg=Qwen2Config.from_pretrained(model_dir,local_files_only=True)
        self.net=Qwen2Model(cfg)
        self.net.load_state_dict({k[6:]:v for k,v in state.items() if k.startswith("model.")},strict=True,assign=True)
        self.net.eval().requires_grad_(False)
        self.w,self.b=[state["v_head.summary."+k].float() for k in ("weight","bias")]
        with torch.device("meta"):
            base=Qwen2ForCausalLM(cfg)
        base.model=self.net
        base.lm_head.weight=self.net.embed_tokens.weight
        self.reference=PRM_MODEL(base).eval().requires_grad_(False)
        self.reference.is_peft_model=False
        self.reference.v_head.summary.load_state_dict({"weight":self.w,"bias":self.b})

    @torch.inference_mode()
    def steps(self,question,steps,check=False):
        # A published empty step still gets its own separator and reward position.
        if not steps or any(not isinstance(s,str) or "\n" in s for s in steps):
            raise ValueError("expected a sequence of individual labeled step strings")
        ids,_,flags=self.prepare(question,"\n".join(steps),self.tok,"\n")
        assert len(ids)<=self.net.config.max_position_embeddings and sum(flags)==len(steps)
        ids,mask,flags=self.batch([ids],[flags],self.tok.pad_token_id)
        h=self.net(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state[flags.bool()].float()
        logits=torch.nn.functional.linear(h,self.w,self.b).flatten()
        audit=None
        if check:
            _,_,ref=self.reference(input_ids=ids,attention_mask=mask,return_probs=True)
            delta=float((ref[flags.bool()]-logits.sigmoid()).abs().max())
            assert delta<=1e-5
            audit={"steps":len(steps),"tokens":ids.numel(),"publisher_max_delta":delta}
            if len(steps)>1:
                prefix,prefix_logits,_=self.steps(question,steps[:1])
                # Different sequence lengths can invoke different BF16 kernels.
                rate=float((prefix_logits.sigmoid()-logits[:1].sigmoid()).abs().max())
                audit["standalone_prefix_probability_delta"]=rate
                assert rate<=.025
        return h,logits,audit


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    reader=Reader(args.repo)
    cases=read(args.cases)
    solutions=read(args.solutions) if args.solutions else None
    if solutions:
        assert {r["group"] for r in cases}==set(solutions) and all(s.strip() for s in solutions.values())
        donors=length_matched_donors(solutions,reader.tok)
        assert all(solutions[k]!=solutions[v] for k,v in donors.items())
    else:
        donors={}
    cache={}
    checks=[]
    with (args.out/"progress.jsonl").open("x",encoding="utf8",buffering=1) as progress:
        for i,r in enumerate(cases):
            assert set(r)=={"case","group","source","question","steps"} and r["case"] not in cache
            h,raw,audit=reader.steps(r["question"],r["steps"],check=i<2)
            if audit: checks.append(dict(case=r["case"],**audit))
            entry={"hidden":h,"raw":raw}
            if solutions:
                for arm,g in (("matched",r["group"]),("shuffled",donors[r["group"]])):
                    q=r["question"]+"\nReference solution for checking the student's reasoning:\n"+solutions[g]
                    _,entry[arm],_=reader.steps(q,r["steps"])
            cache[r["case"]]=entry
            progress.write(json.dumps({"case":r["case"],"steps":len(raw)})+"\n")
    torch.save(cache,args.out/"features.pt")
    receipt={"n":len(cache),"public_sha256":sha(args.cases),"feature_sha256":sha(args.out/"features.pt"),
             "teacher_sha256":WEIGHT,"publisher_commit":PIN,"model_revision":REV,
             "code_sha256":sha(Path(__file__)),"checks":checks,"updates":0,"external_calls":0}
    if solutions:
        receipt.update(donors=donors,solutions_sha256=sha(args.solutions))
    write(args.out/"complete.json",receipt)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cases",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--solutions",type=Path)
    p.add_argument("--repo",type=Path,default=Path(".codex_tmp/skywork_prm_719b56b"))
    run(p.parse_args())
