"""Independent archive replay with token offsets, time strata and multiple training seeds."""
import json
import sys
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..lesson_rank.pack import REP, PARENT
from .exposure import BASE, RAW, OLD, TOK, Tokenizer, extract, fields, unpack, parse, read, sha, write, ROOT
from .choose import mentioned, PACK, load
from .compare import BUNDLE, collect

NUM=re.compile(r"\[(\d+)\]")


def side(text,q):
    return [m for m in NUM.finditer(text) if m[1]!=q]


def indices(tok,text,tokens,q):
    enc=tok.encode(text,add_special_tokens=False)
    assert tokens[:len(enc.ids)]==enc.ids and len(tokens)-len(enc.ids)<=1
    seq=[]
    for m in side(text,q):
        ix=[j for j,(a,b) in enumerate(enc.offsets) if a<m.end(1) and b>m.start(1)]
        assert tok.decode([tokens[j] for j in ix])==m[1]
        seq.append((m[1],ix))
    return seq


def timeline(r,pub,text):
    q,_=extract(pub)
    cur,h=unpack(r)
    assert len(h)==199 and parse(cur)["qid"]==q
    now=parse(cur)["date"]
    card=fields(pub[1]["content"])[1]["可引用历史"]
    assert all(v in h and parse(v)["date"]<now for v in card)
    events=defaultdict(list)
    for v in h:
        t=parse(v)
        assert t["date"]<=now
        events[t["qid"]].append((t["date"],t["result"],v in card))
    source={}
    for item,ev in events.items():
        if len(ev)!=1:
            source[item]="duplicate"
            continue
        date,result,visible=ev[0]
        assert result in ("正确","错误")
        source[item]=("same" if date==now else "on" if visible else "prior")+("_right" if result=="正确" else "_wrong")
    def slot(old):
        return source.get(old,"absent")
    singles=[m[1] for m in side(text,q)]
    labels=sorted(mentioned(text)-{q})
    return dict(id=r["sample_id"],qid=q,refs=singles,labels=labels,single=[slot(v) for v in singles],
                expanded=[slot(v) for v in labels],same=[v for v in labels if slot(v).startswith("same")],
                prior=[v for v in labels if slot(v).startswith(("on","prior"))]),source


def summary(rows):
    out={}
    for col in ("single","expanded"):
        totals=Counter()
        people=Counter()
        for r in rows:
            c=r[col]
            totals.update(c)
            people.update(set(c))
        out[col]=dict(n=sum(totals.values()),mentions=totals,people=people,citing=sum(bool(r[col]) for r in rows),
            only_same=sum(bool(r[col]) and all(v.startswith("same") for v in r[col]) for r in rows),
            earlier=sum(any(v.startswith(("prior","on")) for v in r[col]) for r in rows),
            available=sum("on_right" in r[col] for r in rows))
    return out


def replay(src,out):
    hits=read(src/"exposure01/mentions.jsonl")
    train=read(OLD/"panel01/train.jsonl")
    raw={r["sample_id"]:r for r in read(RAW)}
    train_cases=[timeline(raw[x["id"]],x["public"],x["content"])[0] for x in train]
    pairs=[(i+1,v) for i,t in enumerate(train_cases) for v in t["refs"]]
    assert pairs==[(r["i"],r["old"]) for r in hits]
    write(out/"train.jsonl",train_cases)
    stats={"training":summary(train_cases),"seeds":{}}
    print("train",stats["training"])
    dev=[]
    sources=[]
    public=read(PACK/"public.jsonl")
    for t,p,g in zip(read(RAW.parent/"dev_prompts.jsonl"),public,read(BUNDLE/"gold.jsonl"),strict=True):
        assert t["sample_id"]==p["id"]==g["_key"]
        case,look=timeline(t,p["public"],g["content"])
        dev.append(case)
        sources.append(look)
    assert len(dev)==140 and len(train_cases)==420
    stats["dev"]=summary(dev)
    write(out/"dev.jsonl",dev)
    print("dev",stats["dev"])
    arc=collect(public,load(src/"compare01/summary.json")["receipts"]["protocol"])
    matched={}
    for r in arc:
        i=r["i"]-1
        k=r["id"],r["text"]
        assert r["id"]==dev[i]["id"]
        if k in matched and matched[k]["score"]:continue
        used=mentioned(r["text"])-{dev[i]["qid"]}
        tie=sorted(v for v in used if sources[i].get(v,"").startswith("same"))
        matched[k]=dict(**r,tie=tie,matched=sorted(set(tie)&set(dev[i]["same"])))
    sample=[v for v in matched.values() if v["tie"]]
    write(out/"same_examples.jsonl",sample)
    stats["same_examples"]=dict(unique=len(matched),same=len(sample),same_match=sum(bool(v["matched"]) for v in sample),
        persons=len(set(v["i"] for v in sample)),same_match_persons=len(set(v["i"] for v in sample if v["matched"])),
        history=Counter(str(v["score"]["history_score"]) if v["score"] else "missing" for v in sample))
    tok=Tokenizer.from_file(str(TOK))
    seen=Counter()
    base={r["id"]:r for r in read(BASE/"rollouts.jsonl")}
    for seed,d in [(42,BASE),(314,REP/"joint314"),(2718,REP/"joint2718")]:
        cfg=load(d/"config.json")
        assert cfg["parent"]==PARENT and cfg["seed"]==seed and len(cfg["ids"])==420
        ordered=read(d/"rollouts.jsonl")
        assert [r["id"] for r in ordered]==cfg["ids"] and set(cfg["ids"])==set(base)
        group={r["id"]:r for r in ordered}
        totals=Counter()
        results=[]
        for i,(t,a) in enumerate(zip(train,train_cases,strict=True),1):
            r=group[t["id"]]
            assert all(r[k]==base[t["id"]][k] for k in ("prompt","teacher","gold","keep"))
            assert len(r["kl_gradient"])==len(r["tokens"]) and len(r["ce_gradient"])==len(r["gold"])
            q=a["qid"]
            j=0
            for u,v in zip(r["gold"],r["tokens"]):
                if u!=v:break
                j+=1
            text=tok.decode(r["tokens"],skip_special_tokens=False)
            assert text==r["response"]
            gen=side(text,q)
            issue=False
            counts=Counter()
            for (old,ix),state in zip(indices(tok,t["content"],r["gold"],q),a["single"],strict=True):
                # Training uses visible successes. Retrieval analysis needs unique full-history IDs.
                label="ok" if old in t["good"] else "bad"
                if state!="duplicate":
                    assert (label=="ok")== (state=="on_right")
                else:
                    counts[label+"_duplicate"]+=1
                issue |= label=="bad"
                for k in ix:
                    counts[label+"_n"]+=1
                    counts[label+"_CE"]+=int(r["ce_gradient"][k]>0)
                    if k<=j and k<len(r["tokens"]):
                        counts[label+"_shared"]+=1
                        seen[(label,i,k)]+=1
                        assert r["kl_gradient"][k]>0
            counts["online_cites"]=int(bool(gen))
            if issue:
                counts["affected"]=1
                counts["affected_online_cites"]=int(bool(gen))
                counts["affected_any_good"]=int(any(m[1] in t["good"] for m in gen))
            results.append(dict(i=i,qid=q,shared=j,generated=[m[1] for m in gen],counts=counts))
            totals.update(counts)
        stats["seeds"][str(seed)]=dict(counts=totals,sha=sha(d/"rollouts.jsonl"))
        print(seed,totals)
        write(out/f"seed{seed}.jsonl",results)
    stats["ever_shared"]=Counter(k[0] for k in seen)
    stats["code"]=sha(Path(__file__))
    (out/"summary.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2),"utf8")
    print(stats["same_examples"],stats["ever_shared"])


if __name__=="__main__":
    assert __debug__
    src,out=map(Path,sys.argv[1:])
    out.mkdir()
    replay(src,out)
