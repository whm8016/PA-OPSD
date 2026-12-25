"""Post-hoc directed reading of public V4 cards. No optimization or free generation."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import time

if __package__:
    from . import natural_probe as n
else:
    import natural_probe as n

ARMS = "SABCDE"
DEV = "1bb7eb9dfde07dcefb8694ed018013af5312ff0d15e181660d4ea32a580a1561"
PUBLIC = "706ea23f267492c1fa1cb5f012b29a7e6664af3d8939b161ae7699e0d8e1bf84"
CONFIG = "9dd46aca2639ca9fdbb9b0eaee1fac46ceefbd7d603bfbb6fe5fb2675cb7eeda"
WEIGHT_FILE = "adapter_model.safetensors"
RUN = "v4_opsd128_20261224_r1"
PARENT = "teaching_v4_sft420_20261223_r1/train01_formal/result/adapter"


def stamp(text):
    return datetime.fromisoformat(text.rsplit("\n时间: ",1)[1].splitlines()[0])


def inventory(dev):
    """Public input only. Two empty histories have a separate unscored control."""
    assert n.bind(dev)==PUBLIC and len(dev)==len({x["id"] for x in dev})==140
    events, empty = [], []
    for i,x in enumerate(dev,1):
        assert set(x)=={"id","prediction","public"}
        assert [m["role"] for m in x["public"]]==["system","user"]
        head,tail=x["public"][1]["content"].split("学情记录\n")
        assert tail.splitlines()[1]=="预测诊断："+x["prediction"]
        card=json.loads(tail.splitlines()[0])
        current=n.extract(head.split("\n",1)[1])["stem"]
        old=card["可引用历史"]
        ids=Counter(t.splitlines()[0] for t in old)
        if not old:
            empty.append(i)
        for pos,(item,origin) in enumerate(zip(old,card["原始历史位置"],strict=True),1):
            clean=n.extract(item)
            q=item.splitlines()[0]
            same=stamp(item)==stamp(head)
            assert stamp(item)<=stamp(head) and same==(origin in card["与当前题同刻的历史位置"])
            result=item.rsplit("\n结果: ",1)[1]
            assert result in ("正确","错误") and q not in clean["prefix"]
            events.append(dict(index=i,pos=pos,id=x["id"],current=head.splitlines()[1],
                source=origin,old=q,right=result=="正确",diagnosis=x["prediction"],
                item_hash=n.bind(item),unique=ids[q]==1,same_time=same,
                matches_current=clean["stem"]==current,**clean))
    assert empty==[21,116] and len(events)==522 and sum(x["right"] for x in events)==346
    counts=Counter((x["index"],x["stem"]) for x in events)
    for x in events:
        x["ambiguous"]=counts[x["index"],x["stem"]]>1
        x["clear"]=x["unique"] and not any(x[k] for k in
            ("ambiguous","same_time","image","stem_cut","matches_current"))
    return events,empty


def build(dev,prompt,encode):
    events,empty=inventory(dev)
    prompts={str(i):prompt(x["public"]) for i,x in enumerate(dev,1)}
    suffixes={}
    # Keep source order, including identical stems. Controls are appended after the 522.
    keys=[]
    for x in events:
        i,j=str(x["index"]),str(x["pos"])
        t=x["prefix"]
        s=encode(t)
        for word,token in zip("对错",n.LABELS,strict=True):
            assert encode(t+word)==s+[token]
        suffixes[i+"."+j]=s
        keys.append((i,i+"."+j))
    for idx in empty:
        i=str(idx)
        suffixes[i+".0"]=[]
        keys.append((i,i+".0"))
    assert len(set(keys))==len(suffixes)==524
    assert all(0<len(prompts[i])+len(suffixes[j])<32768 for i,j in keys)
    return prompts,suffixes,[keys[j:j+8] for j in range(0,len(keys),8)]


def relative(arm):
    assert arm in ARMS
    return PARENT if arm=="S" else f"{RUN}/{arm}_full01_gpu/result/adapter"


def check_disk(base,arm,entry):
    folder=base/relative(arm)
    path=folder/WEIGHT_FILE
    assert entry["relative"]==relative(arm)
    assert n.digest(folder/"adapter_config.json")==entry["config"]==(n.CONFIG if arm=="S" else CONFIG)
    assert n.digest(path)==entry["sha"]
    return path


def check_loaded(net,saved):
    import torch
    assert not net.training and net.active_adapter=="default"
    keys=set()
    for k,p in net.named_parameters():
        assert not p.requires_grad and p.grad is None
        if "lora_" in k:
            name=k.replace(".default.",".")
            assert name not in keys and torch.equal(saved[name],p.detach().cpu())
            keys.add(name)
    assert keys==saved.keys() and len(keys)==392 and sum(v.numel() for v in saved.values())==20185088


def run(a):
    import torch
    from transformers import AutoTokenizer, __version__ as tv
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from scripts.experiments.study_cards import content_opsd as op
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    start=time.time()
    a.out.mkdir(parents=True,exist_ok=False)
    dev=Path("dev.jsonl")
    manifest=Path("manifest.json")
    assert __debug__ and n.digest(dev)==DEV and n.digest(manifest)==a.sha
    weights=json.loads(manifest.read_text(encoding="utf8"))
    assert set(weights)==set(ARMS) and weights["S"]["sha"]==n.WEIGHT
    assert len({x["sha"] for x in weights.values()})==6
    runs=Path.home()/"opsd-bupt"/"runs"
    paths={arm:check_disk(runs,arm,weights[arm]) for arm in ARMS}
    assert torch.cuda.is_bf16_supported() and n.bind(op.verified_base(Path("."),a.base))==n.PIN
    tok=AutoTokenizer.from_pretrained(a.base,local_files_only=True)
    p,s,batches=build(n.rows(dev),lambda c:op.ids(tok,c),lambda t:tok.encode(t,add_special_tokens=False))
    n.write(a.out/"tokens.json",dict(prompts=p,suffixes=s,batches=batches))
    torch.manual_seed(42)
    net=op.baseline.new_student(a.base)
    reduce_mlp_peak(net,training_only=False)
    checks={}
    with (a.out/"scores.jsonl").open("x",encoding="utf8") as f:
        for arm in ARMS:
            saved=load_file(str(paths[arm]))
            set_peft_model_state_dict(net,saved,adapter_name="default")
            net.requires_grad_(False).eval()
            check_loaded(net,saved)
            count=0
            # Autocast state ends before the next adapter is copied.
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                for j,b in enumerate(batches):
                    z=n.predict(net,p,s,b,"full","cuda",tok.eos_token_id)
                    for (i,k),logits in zip(b,z,strict=True):
                        seq=p[i]+s[k]
                        print(json.dumps(dict(arm=arm,batch=j,key=k,length=len(seq),
                            tokens=n.bind(seq),logits=logits),allow_nan=False),file=f)
                        count+=1
                    f.flush()
                    if j%10==0 or j==len(batches)-1:
                        print(arm,j+1,len(batches),count,round(time.time()-start,2),flush=True)
            check_loaded(net,saved)
            check_disk(runs,arm,weights[arm])
            assert count==524
            checks[arm]=dict(sha=weights[arm]["sha"],before=True,after=True,rows=count)
    n.write(a.out/"done.json",dict(n=140,with_history=138,events=522,scored=3132,
        controls=12,empty=[21,116],arms=ARMS,base=n.BASE,parent=n.WEIGHT,dev=DEV,
        labels=n.LABELS,manifest=a.sha,checks=checks,api=0,updates=0,frozen=True,
        mode="full",seed=42,peak=torch.cuda.max_memory_allocated(),seconds=time.time()-start,
        transformers=tv,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
        script=n.digest(Path(__file__)),files={k:n.digest(a.out/k) for k in ("tokens.json","scores.jsonl")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--sha",required=True)
    run(parser.parse_args())
