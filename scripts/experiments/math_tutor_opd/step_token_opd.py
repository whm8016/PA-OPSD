"""Distill a frozen tutor's next-token distribution on public student rollout prefixes."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import requests
import torch
import torch.nn.functional as F
from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .public_revision import read, save, tutor_prefix
from .train import response_logits, snapshot

SYSTEM = "You are a math tutor. Give one actionable hint that points toward the student's error. Do not reveal the final answer. Use at most two sentences."
ARMS = ("sft", "public", "matched", "shuffled")


def messages(question, note=""):
    private = "\nPrivate diagnostic note: " + note if note else ""
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": question + private + "\nWrite the next tutor reply."}]


def sparse_kl(logits, token_ids, log_probs):
    """KL over shared teacher top tokens and one bin for every remaining token."""
    idx = torch.as_tensor(token_ids, device=logits.device)
    if len(set(token_ids)) != len(token_ids) or not len(token_ids):
        raise ValueError("expected distinct shared token IDs")
    q = torch.as_tensor(log_probs, dtype=torch.float64, device=logits.device).detach().exp()
    if not torch.isfinite(q).all() or q.sum() > 1.000001:
        raise ValueError("invalid unnormalized teacher probabilities")
    q = torch.cat((q,(1-q.sum()).clamp_min(0).reshape(1)))
    q = (q/q.sum()).float()
    logits = logits.float()
    tail = logits.index_fill(0,idx,-torch.inf).logsumexp(0).reshape(1)
    logp = torch.cat((logits[idx],tail)) - logits.logsumexp(0)
    return F.kl_div(logp,q,reduction="sum")


class FrozenTeacher:
    def __init__(self, url, common, eos):
        if not url.startswith("http://127.0.0.1:"):
            raise ValueError("local teacher required")
        self.url = url
        self.session = requests.Session()
        self.common = common
        self.eos = eos

    def post(self, path, payload):
        res=self.session.post(self.url+path,json=payload,timeout=120)
        res.raise_for_status()
        return res.json()

    def prefix(self, prompt):
        raw=self.post("/apply-template",{"messages":prompt})["prompt"]
        return self.post("/tokenize",{"content":raw,"add_special":False,"parse_special":True})["tokens"]

    def target(self, prefix, sampled):
        if any(t not in self.common for t in sampled):
            raise ValueError("student trajectory uses an unmapped teacher token")
        tokens=prefix+sampled
        res=self.post("/completion",dict(prompt=tokens,n_predict=1,temperature=0,n_probs=32,
                          post_sampling_probs=False,cache_prompt=False,seed=20261212,return_tokens=True))
        assert not res["truncated"] and res["tokens_evaluated"]==len(tokens)
        probs=res["completion_probabilities"][0]["top_logprobs"]
        retained=[v for v in probs if v["id"] in self.common or v["id"]==self.eos]
        return [v["id"] for v in retained],[v["logprob"] for v in retained]


def offsets(tail,eos):
    stop=tail.index(eos) if eos in tail else len(tail)
    return [n for n in (0,2,5,9) if n<=stop]


def sample(net, prompt, max_tokens, stochastic, eos):
    ids=torch.tensor([prompt],device=net.device)
    net.eval()
    opts={"do_sample":True,"temperature":0.8,"top_p":0.95,"top_k":20} if stochastic else {"do_sample":False}
    with torch.no_grad():
        seq=net.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=max_tokens,
                         eos_token_id=eos,pad_token_id=eos,repetition_penalty=1.1,use_cache=True,**opts)
    return seq[0,len(prompt):].tolist()


def main(args):
    torch.set_num_threads(4)
    set_seed(args.seed)
    out=args.out
    out.mkdir(exist_ok=False,parents=True)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    net=PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
                                  dtype=torch.float32),args.anchor,is_trainable=True)
    eos=tok.eos_token_id
    proof=read(args.proof)
    assert proof["end_token_id"]==eos and proof["ordinary_count"]==len(read(args.model/"vocab.json"))
    assert proof["student_vocab_sha256"]==hashlib.sha256((args.model/"vocab.json").read_bytes()).hexdigest()
    common=set(read(args.model/"vocab.json").values())-set(proof["excluded_ids"])
    assert 128247 not in common and len(common)==proof["shared_count"]
    teacher=FrozenTeacher(args.server,common,eos)
    dataset=read(args.train)
    base=copy.deepcopy(get_peft_model_state_dict(net))
    anchor=snapshot(net,lambda n:"lora_" in n)
    masks=[p for p in net.parameters() if p.requires_grad]
    assert all("lora_" in n for n,p in net.named_parameters() if p.requires_grad) and masks
    cases=dataset[:2] if args.short else dataset
    dev=read(args.cases)
    if args.short:dev=[dev[0],next(c for c in dev if c["is_correct"])]
    save(out/"cases.json",dev)
    cfg=dict(arms=list(ARMS),training_seed=args.seed,input_sha256=hashlib.sha256((out/"cases.json").read_bytes()).hexdigest(),
             anchor=anchor,anchor_file_sha256=hashlib.sha256((args.anchor/"adapter_model.safetensors").read_bytes()).hexdigest(),
             engine_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),dataset_sha256=hashlib.sha256(args.train.read_bytes()).hexdigest(),
             groups=[r["group"] for r in cases],lr=args.lr,short=args.short,
             rollout={"temperature":0.8,"top_p":0.95,"top_k":20,"max_new_tokens":12,"repetition_penalty":1.1},
             evaluation={"sample":False,"max_new_tokens":80,"repetition_penalty":1.1})
    save(out/"config.json",cfg)
    def public_ids(prompt):
        return tok.encode(tok.apply_chat_template(messages(prompt),tokenize=False,add_generation_prompt=True),add_special_tokens=False)
    fixed=teacher.prefix(messages(cases[0]["public"],cases[0]["reason"]))
    before=teacher.target(fixed,[])
    verification={}
    for arm in ARMS:
        folder=out/arm
        folder.mkdir()
        set_peft_model_state_dict(net,base)
        assert snapshot(net,lambda n:"lora_" in n)==anchor
        opt=torch.optim.AdamW(masks,lr=args.lr,weight_decay=0)
        logs=[]
        for i,row in enumerate(cases):
            prompt=public_ids(row["public"])
            set_seed(args.seed+i)
            sampled=sample(net,prompt,12,True,eos)
            assert sampled
            ix=offsets(sampled,eos)
            note=row["reason"] if arm=="matched" else row["shuffled"] if arm=="shuffled" else ""
            prefix=teacher.prefix(messages(row["public"],note))
            targets=[teacher.target(prefix,sampled[:j]) for j in ix]
            net.train()
            opt.zero_grad(set_to_none=True)
            gold=tok.encode(row["gold"],add_special_tokens=False)+[eos]
            ce=F.cross_entropy(response_logits(net,prompt,gold),torch.tensor(gold))
            # A dummy last token is required only when a prefix ends exactly at the rollout budget.
            states=response_logits(net,prompt,sampled+[eos])[ix]
            kl=torch.stack([sparse_kl(x,*y) for x,y in zip(states,targets,strict=True)]).mean()
            delta=None
            if args.short and arm=="matched":
                public=teacher.prefix(messages(row["public"]))
                other=[teacher.target(public,sampled[:j]) for j in ix]
                kl_public=torch.stack([sparse_kl(x,*y) for x,y in zip(states,other,strict=True)]).mean()
                gradients=torch.autograd.grad(kl-kl_public,masks,retain_graph=True,allow_unused=True)
                delta=float(sum(g.float().square().sum() for g in gradients if g is not None).sqrt())
            (ce if arm=="sft" else ce+kl).backward()
            grad=float(torch.nn.utils.clip_grad_norm_(masks,1))
            assert 0 < grad < float("inf") and torch.isfinite(kl)
            opt.step()
            logs.append(dict(group=row["group"],donor=row["donor"],sampled=sampled,offsets=ix,targets=targets,
                             prefix_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),note=note,ce=float(ce.detach()),
                             kl=float(kl.detach()),grad=grad,note_gradient_delta=delta))
            save(folder/"steps.json",logs)
        net.save_pretrained(folder/"adapter")
        end=snapshot(net,lambda n:"lora_" in n)
        assert end!=anchor
        current=get_peft_model_state_dict(net)
        change=[]
        peft=net.peft_config["default"]
        for name,old_a in base.items():
            if ".lora_A." in name:
                b=name.replace(".lora_A.",".lora_B.")
                diff=current[b].float()@current[name].float()-base[b].float()@old_a.float()
                change.append(float((diff*(peft.lora_alpha/peft.r)).square().sum()))
        assert change and all(v>0 for v in change)
        verification[arm]=dict(start=anchor,end=end,steps=len(logs),changed_layers=len(change),
                               effective_change_l2=sum(change)**0.5)
        outputs=[]
        for c in dev:
            prompt=public_ids(tutor_prefix(c))
            tail=sample(net,prompt,80,False,eos)
            outputs.append(dict(c,generated_teacher_utterance=tok.decode(tail,skip_special_tokens=True).strip(),reply_ids=tail))
        save(out/(arm+".json"),outputs)
    first=[read(out/a/"steps.json")[0] for a in ARMS]
    for k in ("sampled","offsets","prefix_sha256","ce"):
        assert all(row[k]==first[0][k] for row in first)
    after=teacher.target(fixed,[])
    assert before[0]==after[0] and max(abs(a-b) for a,b in zip(before[1],after[1],strict=True))<1e-5
    if args.short:assert all(s["note_gradient_delta"]>0 for s in read(out/"matched/steps.json"))
    save(out/"verification.json",dict(arms=verification,frozen_probe=[before,after],teacher_model_sha256=proof["teacher_sha256"]))
    save(out/"status.json",dict(state="complete",n=len(dev),external_calls=0))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("model","anchor","train","cases","out","proof"):parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--server",required=True)
    parser.add_argument("--short",action="store_true")
    parser.add_argument("--seed",type=int,default=20261212)
    parser.add_argument("--lr",type=float,default=2e-5)
    opts=parser.parse_args()
    if opts.out.exists():
        parser.error("output directory already exists")
    try:main(opts)
    except BaseException as exc:
        if opts.out.exists() and not (opts.out/"status.json").exists():
            save(opts.out/"status.json",dict(state="failed",error=repr(exc)))
        raise
