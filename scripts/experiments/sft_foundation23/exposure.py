"""Track training exposure by current vs historical role and evidence composition."""
import sys
from collections import Counter
from statistics import mean
from .common import *
from .loss_audit import describe

V_EVIDENCE=B/"harness_forward140_20261223_r1/target02/training.jsonl"
A_EVIDENCE=R/"transfer01/review.jsonl"
RETAIN=B/"live_harness_20261222_r1/pack02/retain/sft420.jsonl"

def state(lst):
    outcomes={s.split("结果: ")[-1] for s in lst}
    assert outcomes<={"正确","错误"}
    return "both" if len(outcomes)==2 else "correct" if "正确" in outcomes else "incorrect" if outcomes else "none"

def main(out):
    output={}
    membership={}
    dev=rows(dataset("V4")/"dev.jsonl")
    d=[describe(t) for t in dev]
    dk={t["q"] for t in d}
    allowed={t["id"] for t in rows(dataset("A")/"train.jsonl")}
    assert len(allowed)==128 and len(dk)==92
    sources={n:dataset(n)/"train.jsonl" for n in ["V4","A","M"]}
    sources["retain"]=RETAIN
    rows_by={}
    for variant,path in sources.items():
        t=rows(path)
        assert not set(r["id"].split("||")[0] for r in t)&set(r["id"].split("||")[0] for r in dev)
        evidence=V_EVIDENCE if variant in ("V4","retain") else A_EVIDENCE
        ev={x["id"]:x for x in rows(evidence)}
        assert set(ev)=={s["id"] for s in t}
        h=set()
        e=set()
        q=set()
        counters=Counter()
        local=[]
        for x in t:
            z=describe(x)
            q.add(z["q"])
            cards=json.loads(x["public"][1]["content"].split("学情记录\n")[1].splitlines()[0])["可引用历史"]
            src=ev[x["id"]]
            text=src.get("text",src.get("target","").removesuffix("<|im_end|>"))
            assert text==x["content"]
            markers=src["evidence"]
            assert all(m in cards for m in markers)
            h.update(z["hist"])
            e.update(m.splitlines()[0] for m in markers)
            counters[z["q"]]+=1
            local.append(dict(id=x["id"],q=z["q"],image=z["image"],candidate=state(cards),
                selected=state(markers),salute=text.startswith("小同学"),old=text.startswith("你之前"),
                length=len(encode(text))+1,right=z["right"],wrong=z["wrong"],panel=x["id"] in allowed,
                evidence=[m.splitlines()[0] for m in markers]))
        assert e<=h and not q&dk
        save(out/(variant+".jsonl"),local)
        rows_by[variant]=local
        membership[variant]=(q,h,e)
        stats={}
        for name,g in [("all",local),("panel128",[x for x in local if x["panel"]])]:
            assert (len(g)==128 if name=="panel128" else len(g)==len(t))
            stats[name]=dict(n=len(g),q=len({k["q"] for k in g}),salute=sum(x["salute"] for x in g),
                old=sum(x["old"] for x in g),tokens=mean(x["length"] for x in g),
                hist_right=sum(x["right"] for x in g),hist_wrong=sum(x["wrong"] for x in g),
                by_evidence=Counter(x["selected"] for x in g),by_card=Counter(x["candidate"] for x in g),
                when_both=Counter(x["selected"] for x in g if x["candidate"]=="both"))
        output[variant]=dict(sha=sha(path),evidence=sha(evidence),distributions=stats,
                effective_questions=len(t)**2/sum(i*i for i in counters.values()),top2=sum(v for _,v in counters.most_common(2)))
        print(variant,stats["all"],flush=True)
    assert {z["id"] for z in rows_by["V4"]}=={z["id"] for z in rows_by["retain"]}
    assert rows_by["V4"]!=rows_by["retain"]
    summary={}
    for name,parts in [("V4",["V4"]),("A",["retain","A"]),("M",["V4","M"])]:
        current,history,used=[set.union(*sets) for sets in zip(*(membership[k] for k in parts))]
        assert not current&dk
        records=[]
        for j,(x,t) in enumerate(zip(dev,d,strict=True),1):
            q=t["q"]
            role="evidence" if q in used else "card_only" if q in history else "absent"
            records.append(dict(i=j,id=x["id"],q=q,role=role,image=t["image"]))
        save(out/(name+"_dev.jsonl"),records)
        summary[name]=dict(parts=parts,current=len(current&dk),n=len(records),k=len(dk),
            n_role=Counter(r["role"] for r in records),k_role=Counter({s:len({r["q"] for r in records if r["role"]==s})
                    for s in ["evidence","card_only","absent"]}))
        print(name,summary[name])
    dump(out/"verified.json",dict(stats=output,dev=summary,script=sha(Path(__file__)),api=0))

if __name__=="__main__":
    main(Path(sys.argv[1]))
