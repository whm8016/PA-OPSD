"""Frozen number/operator subset. Recheck saved raw vocabulary vectors on CPU only."""
from pathlib import Path
import math
import re
import sys
from . import R, SRC, read, sha, rows, lines, dump, hidden
from .cue import ARMS, summarize
from .panel import get_plan

SPEC = R/"数字和运算约定.md"
SPEC_PIN = "8f556fbf2ca7ec46f489a72df24f22214d4c27448a23c299cdada285654cdf0e"
POOL_PIN = "000f9c25f438f5387302e3242eb94e9520f9fbe5ae6856a3c47d480b932e0f7c"
POSITIONS = [12,27,31,47,95,106,119,122]


def concrete(a,b):
    assert a!=b
    return any(re.fullmatch(k,a) and re.fullmatch(k,b) for k in (r"[0-9]",r"[加减乘除]"))


def lock():
    assert sha(SPEC)==SPEC_PIN
    folder=R/"cueplan01"
    assert sha(folder/"verified.json")==POOL_PIN
    cfg=read(folder/"verified.json")
    assert sha(folder/"labels.jsonl")==cfg["labels"] and sha(folder/"batch.jsonl")==cfg["batch"]
    data=rows(folder/"labels.jsonl")
    panel=get_plan()
    assert len(data)==128 and not panel["sealed"]
    assert [x["id"] for x in data]==panel["fit"]
    cards=[]
    for i,x in enumerate(data):
        assert i==x["i"]
        m=x.get("local")
        assert bool(m)==x["eligible"]
        path="none"
        if m:
            path="arithmetic" if concrete(m["before"],m["after"]) else "other"
            assert not m["trained_with_reason"]
        cards.append(dict(i=i,q=x["q"],group=path,k=m["k"] if m else None,image=x["image"]))
    assert [z["i"]+1 for z in cards if z["group"]=="arithmetic"]==POSITIONS
    assert sum(z["group"]=="other" for z in cards)==14
    return data,cards


def check(first,old,new,comparison,ref):
    import torch
    v=first.double()
    assert v.ndim==1 and torch.isfinite(v).all() and old!=new and min(old,new)>=0
    mx=v.max()
    top=int(v.argmax())
    po,pn=(float(x) for x in v.softmax(0)[[old,new]])
    d=float(v[new]-v[old])
    effect=(pn-po)-(ref["new"]-ref["old"])
    assert top==comparison["top"] and abs(d-comparison["margin"])<1e-10
    for val,k in [(pn,"new"),(po,"old"),(effect,"direction")]:
        assert math.isclose(val,comparison[k],rel_tol=1e-10,abs_tol=1e-14)
    def rank(idx):
        return 1+int((v>v[idx]).sum())
    new_first=rank(new)==1
    strict=new_first and int((v==mx).sum())==1
    favor=d>0
    toward=favor and effect>0
    full=toward and comparison["avg"]>0
    return dict(rank_new=rank(new),rank_old=rank(old),tied_at_max=int((v==mx).sum()),
                unique=strict,among_top=new_first,chosen=top==new,prefer=favor,
                toward=toward,mean_after=full,all_four=full and strict)


def tails(block,first,seq):
    """Use the independent first logits, then only condition on the corresponding continuation."""
    import torch
    assert len(seq)>0 and block.shape==(len(seq),len(first))
    assert all(0<=y<len(first) for y in seq)
    v=torch.cat([first[None],block[1:]]).to(torch.float64)
    ids=torch.tensor(seq)
    values=v[torch.arange(len(ids)),ids]-torch.logsumexp(v,dim=1)
    assert torch.isfinite(values).all()
    return values.tolist()


def details(item,plan,x,weights):
    import torch
    from safetensors import safe_open
    m=plan["local"]
    assert item["i"]==plan["i"]==x["i"] and x["id"]==plan["id"] and item["q"]==plan["q"]
    assert (item["k"],item["old"],item["new"])==(m["k"],m["old"],m["new"])
    assert m["k"]==len(x["prefix"]) and item["reason_used"]==m["trained_with_reason"]
    loc={}
    with safe_open(weights,framework="pt",device="cpu") as f:
        for a in ARMS:
            s=item["scores"][a]
            g=f.get_tensor(a)
            assert g.shape==(152064,)
            paths=[f.get_tensor(a+str(j)) for j in range(2)]
            assert torch.equal(paths[0][0],paths[1][0])
            for j,mat in enumerate(paths):
                which="new" if j==plan["winner"] else "old"
                assert x["choices"][j][0]==item[which]
                logs=tails(mat,g,x["choices"][j])
                cmp=s[which+"_path"]
                assert len(logs)==len(cmp["lp"])
                assert all(abs(u-v)<1e-9 for u,v in zip(logs,cmp["lp"],strict=True))
                assert abs(math.fsum(logs)-cmp["total"])<1e-9
                assert abs(math.fsum(logs)/len(logs)-cmp["avg"])<1e-9
            assert abs(s["new_path"]["avg"]-s["old_path"]["avg"]-s["avg"])<1e-10
            loc[a]=check(g,m["old"],m["new"],s,item["base"])
    return dict(i=item["i"],q=item["q"],k=m["k"],before=m["before"],after=m["after"],
                approved=plan["approved"],covered=m["covered"],reason=m["trained_with_reason"],ranks=loc)


def collect(people,records,groups):
    metrics={}
    for k,indices in groups.items():
        items=[row for row in records if row["i"] in indices]
        assert len(indices)==len(items)>0
        values=summarize(items,people)
        audit={}
        for a in ARMS:
            entries=[people[z["i"]]["ranks"][a] for z in items]
            totals={field:sum(x[field] for x in entries) for field,b in entries[0].items() if type(b) is bool}
            assert totals["chosen"]==values["top"][a] and totals["prefer"]==values["margin"]["positive"][a]
            assert totals["all_four"]<=totals["mean_after"]<=totals["toward"]<=totals["prefer"]
            audit[a]=totals
        metrics[k]=dict(values=values,paths=audit,
                covered=sum(people[z["i"]]["covered"] for z in items),
                approved=sum(people[z["i"]]["approved"] for z in items),
                trained_with_reason=sum(people[z["i"]]["reason"] for z in items))
    return metrics


def run(dest,source):
    import torch
    torch.set_num_threads(1)
    t,cards=lock()
    assert sha(dest/"verified.json")==read(dest/"review.json")["summary"]
    assert sha(dest/"payload/bind.json")==read(dest/"review.json")["bind"]
    assert sha(source/"verified.json")==read(source/"review.json")["summary"]
    v=read(source/"verified.json")
    assert v["plan"]==POOL_PIN and v["pairs"]==22 and v["forward"]==128 and v["steps"]==v["api"]==0
    assert sha(source/"returned.json")==v["archive"] and sha(source/"measured.jsonl")==v["rows"]
    assert read(source/"review.json")["validator"]==sha(SRC/"cue.py")
    assert v["reference"]==sha(dest/"verified.json")
    original={z["i"]:z for z in rows(dest/"measured.jsonl") if z["which"]=="local"}
    assert sha(dest/"measured.jsonl")==read(dest/"verified.json")["row"]
    inputs=rows(R/"cueplan01/batch.jsonl")
    records=rows(source/"measured.jsonl")
    weights=read(source/"returned.json")["files"]
    assert len(records)==len(original)==22 and len(inputs)==128
    assert [r["i"] for r in records]==[i for i,x in enumerate(t) if x["eligible"]]
    for row in records:
        i=row["i"]
        assert original[i]["score"]["base"]==row["base"]
        path=f"result/{i}.safetensors"
        assert sha(source/path)==weights[path]
        cards[i].update(details(row,t[i],inputs[i],source/path))
    groups={k:{x["i"] for x in cards if x["group"]==k} for k in ("arithmetic","other")}
    groups["all"]=groups["arithmetic"]|groups["other"]
    groups["text"]={i for i in groups["all"] if not cards[i]["image"]}
    result=collect(cards,records,groups)
    assert all(result[k]["values"]==v["stats"][k] for k in ("all","text"))
    return cards,result


if __name__=="__main__":
    hidden()
    action,name,*opts=sys.argv[1:]
    assert re.fullmatch("digit(plan|check)[0-9]+",name)
    target=R/name
    target.mkdir()
    if action=="prepare":
        data,all_rows=lock()
        assert not opts
        assert not list(R.glob("cue_fit*/verified.json"))
        extra={"positions":POSITIONS}
    else:
        assert action=="check" and len(opts)==3 and all(o.replace("_","").isalnum() for o in opts)
        plan,target_job,source=[R/path for path in opts]
        meta=read(plan/"verified.json")
        assert meta["source"]==POOL_PIN and meta["spec"]==SPEC_PIN and meta["program"]==sha(Path(__file__))
        assert meta["rows"]==sha(plan/"people.jsonl")
        assert rows(plan/"people.jsonl")==lock()[1]
        all_rows,values=run(target_job,source)
        extra=dict(inputs={d.name:sha(d/"verified.json") for d in (plan,target_job,source)},stats=values)
    lines(target/"people.jsonl",all_rows)
    dump(target/"verified.json",dict(source=POOL_PIN,spec=SPEC_PIN,program=sha(Path(__file__)),
        rows=sha(target/"people.jsonl"),n=128,fit=0,api=0,steps=0,forward=0,**extra))
    print(name,128,POSITIONS)
