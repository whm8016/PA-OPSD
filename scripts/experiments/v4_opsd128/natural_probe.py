"""Fixed stem prefix, last-token 对/错 readout only. All model weights frozen."""
import argparse
from collections import Counter, defaultdict
import json
import re
import time
from pathlib import Path

if __package__:
    from .probe import BASE, PANEL, PIN, WEIGHT, LABELS, digest, bind, rows, write, cases
else:
    from probe import BASE, PANEL, PIN, WEIGHT, LABELS, digest, bind, rows, write, cases

FIT = "7b9832c614dca37e52519b914865974754be16ca27dcfaeed5fa2def832ddea2"
CONFIG = "3d16c22dc60ff00b7b06c8512bd40928b5789d28351365ec88f046412d1d5040"
ARMS = "BCDE"
IMAGE = re.compile(r"question_\d+-image_\d+")
# Explicitly omit appended calculations, inline alternatives and dangling figure labels.
OMIT = {"[3647]":r"$$13\times 27+27=378$$", "[2675]":r"$$13\times 28+28=392$$",
        "[3810]":"$$169+99=268$$", "[1324]":"（填“>”", "[2578]":"（填“奇数”",
        "[2275]":"图①"}


def extract(item):
    body = item.split("\n知识点: ",1)[0]
    q, question = body.split("\n",1)
    kind, stem = question.split(": ",1)
    assert re.fullmatch(r"\[\d+\]", q) and kind in ("填空", "单选")
    stem, sep, _ = stem.partition("\nA: ")
    assert bool(sep) == (kind == "单选")
    if q in OMIT:
        stem, sep, _ = stem.partition(OMIT[q])
        assert sep
    stem = IMAGE.sub("",stem).translate({0x200b:None, 0x200d:None})
    stem = " ".join(stem.split())
    assert stem and not re.search(r"\[\d+\]|question_|image_|(?:[ABCD]|答案|结果|时间|知识点)[:：]|<\||答：",stem)
    return dict(stem=stem, option_removed=kind=="单选", image=bool(IMAGE.search(body)),
                stem_cut=q in OMIT, prefix=f"小同学，之前那道“{stem}”的题，你当时答")


def events(fit):
    tests = {}
    for _, t in cases(fit, "B"):
        key = t["index"],t["pos"]
        x = fit[t["index"]-1]
        assert set(x["teachers"]) == set(ARMS)
        card = json.loads(x["public"][1]["content"].split("学情记录\n")[1].splitlines()[0])
        item = card["可引用历史"][t["pos"]-1]
        clean = extract(item)
        assert item.splitlines()[0] == t["old"] and clean["prefix"].endswith("你当时答")
        assert t["old"] not in clean["prefix"]
        tests[key] = dict(**clean, item_hash=bind(item), old=t["old"], id=x["id"])
    assert len(tests)==450
    seen = Counter((v["id"],v["stem"]) for v in tests.values())
    for v in tests.values():
        v["ambiguous"] = seen[v["id"],v["stem"]] > 1
    return tests


def build(fit, prompt, encode):
    snippets = events(fit)
    prompts, suffixes, links = {}, {}, defaultdict(list)
    for (i, pos), meta in snippets.items():
        t = meta["prefix"]
        s = encode(t)
        for word,label in zip("对错",LABELS,strict=True):
            assert encode(t+word) == s + [label]
        suffixes[bind(s)] = s
        x = fit[i-1]
        for a in ARMS:
            chat = x["teachers"][a]
            assert chat[0] == x["public"][0] and chat[1]["content"].startswith(x["public"][1]["content"])
            h = bind(chat)
            if h not in prompts:
                prompts[h] = prompt(chat)
            assert 0 < len(prompts[h])+len(s) < 32768
            links[(h,bind(s))].append([i,pos,a])
    return prompts,suffixes,links


def schedule(prompts,suffixes,links,mode):
    """Length buckets. With caching one prompt feeds every old problem on that card."""
    if mode == "full":
        order = sorted(links,key=lambda k:len(prompts[k[0]])+len(suffixes[k[1]]))
        return [order[i:i+8] for i in range(0,len(order),8)]
    assert mode == "cache"
    by_prompt = defaultdict(list)
    for k in links:
        by_prompt[k[0]].append(k)
    order = sorted(by_prompt,key=lambda h:len(prompts[h]))
    return [[k for h in order[i:i+6] for k in by_prompt[h]] for i in range(0,len(order),6)]


def predict(net, prompts, suffixes, batch, mode, device, pad):
    """A cached suffix attends only to its own prompt and earlier suffix tokens."""
    import torch
    def padded(items):
        width = max(map(len,items))
        x = torch.tensor([[pad]*(width-len(s))+s for s in items],device=device,dtype=torch.long)
        m = torch.tensor([[0]*(width-len(s))+[1]*len(s) for s in items],device=device,dtype=torch.long)
        return x,m
    def call(x,m,past=None,cache=False):
        pos = (m.cumsum(-1)-1).clamp_min(0)[:,-x.size(1):]
        return net(input_ids=x, attention_mask=m, position_ids=pos, past_key_values=past,
                   logits_to_keep=1, use_cache=cache)
    if mode=="cache":
        hs = list(dict.fromkeys(h for h,s in batch))
        x,m = padded([prompts[h] for h in hs])
        past = call(x,m,cache=True).past_key_values
        selected = torch.tensor([hs.index(h) for h,s in batch],device=device,dtype=torch.long)
        past.batch_select_indices(selected)
        y,n = padded([suffixes[s] for h,s in batch])
        mask = torch.cat((m.index_select(0,selected),n),dim=-1)
        assert mask.size(1)<32768
        out = call(y,mask,past=past,cache=True)
    else:
        assert mode=="full"
        x,m = padded([prompts[h]+suffixes[s] for h,s in batch])
        out = call(x,m)
    z = out.logits[:,-1].float()
    assert torch.isfinite(z).all()
    return z[:,LABELS].tolist()


def run(a):
    import torch
    from transformers import AutoTokenizer, __version__ as tv
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from scripts.experiments.study_cards import content_opsd as op
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    start = time.time()
    a.out.mkdir(parents=True,exist_ok=False)
    assert __debug__ and digest(a.fit)==FIT and torch.cuda.is_bf16_supported()
    assert bind(op.verified_base(a.pin,a.base))==PIN
    w = a.adapter/"adapter_model.safetensors"
    assert digest(w)==WEIGHT and digest(a.adapter/"adapter_config.json")==CONFIG
    tok = AutoTokenizer.from_pretrained(a.base,local_files_only=True)
    def encode(t): return tok.encode(t,add_special_tokens=False)
    prompts,suffixes,links = build(rows(a.fit),lambda c:op.ids(tok,c),encode)
    batches = schedule(prompts,suffixes,links,a.mode)
    write(a.out/"tokens.json",dict(prompts=prompts,suffixes=suffixes))
    torch.manual_seed(42)
    net = op.baseline.new_student(a.base)
    reduce_mlp_peak(net,training_only=False)
    saved = load_file(str(w))
    set_peft_model_state_dict(net,saved,adapter_name="default")
    net.requires_grad_(False).eval()
    def check():
        assert not net.training and net.active_adapter=="default"
        n = 0
        for k,p in net.named_parameters():
            assert not p.requires_grad and p.grad is None
            if "lora_" in k:
                assert torch.equal(saved[k.replace(".default.",".")],p.detach().cpu())
                n += p.numel()
        assert n==20185088==sum(p.numel() for p in saved.values()) and digest(w)==WEIGHT
    check()
    counts = 0
    checks = []
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16),(a.out/"scores.jsonl").open("x",encoding="utf8") as f:
        for j,batch in enumerate(batches):
            z = predict(net,prompts,suffixes,batch,a.mode,"cuda",tok.eos_token_id)
            if a.mode=="cache" and j%10==0:
                indexes = sorted({0,len(batch)//3,2*len(batch)//3,len(batch)-1})
                reference = predict(net,prompts,suffixes,[batch[i] for i in indexes],"full","cuda",tok.eos_token_id)
                for k,r in zip(indexes,reference,strict=True):
                    checks.append(dict(key=batch[k], cached=z[k], direct=r))
            for (h,s),value in zip(batch,z,strict=True):
                seq = prompts[h]+suffixes[s]
                print(json.dumps(dict(batch=j,chat=h,suffix=s,links=links[h,s],logits=value,
                                     length=len(seq),tokens=bind(seq)),allow_nan=False),file=f)
                counts+=len(links[h,s])
            f.flush()
            if j%5==0: print(j+1,len(batches),counts,round(time.time()-start,2),flush=True)
    check()
    assert counts==1800
    write(a.out/"checks.json",checks)
    write(a.out/"done.json",dict(n=128, events=450, scored=counts, unique_scores=len(links), arms=ARMS,
          prompts=len(prompts), suffixes=len(suffixes), mode=a.mode, base=BASE, panel=PANEL,
          adapter=WEIGHT, fit=FIT, labels=LABELS, api=0, updates=0, frozen=True, seed=42,
          peak=torch.cuda.max_memory_allocated(), seconds=time.time()-start, transformers=tv,
          torch=torch.__version__, gpu=torch.cuda.get_device_name(), script=digest(Path(__file__)),
          files={k:digest(a.out/k) for k in ("tokens.json","scores.jsonl","checks.json")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("base","adapter","pin","fit","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--mode",choices=["cache","full"],default="cache")
    run(parser.parse_args())
