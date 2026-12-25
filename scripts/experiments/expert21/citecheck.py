"""Descriptive, not an intervention. Compare 7B draft IDs with matched and same-question cards."""
from collections import Counter
from statistics import mean
from . import ROOT, REF, card, dump, lines, material, qid, sha


def markers(i,r):
    x,d,_,_=r
    current=qid(x)
    facts={REF.fullmatch(h.splitlines()[0])[1]: h.rsplit("结果: ",1)[1] for h in card(x)["可引用历史"]}
    numbers=REF.findall(d["content"])
    old=[v for v in dict.fromkeys(numbers) if v!=current]
    outside=[v for v in old if v not in facts]
    first=old[0] if old else None
    return dict(i=i,id=x["id"],query=current,current=current in numbers,
                raw=numbers,cited=bool(numbers),facts=facts,old=old,first=first,
                first_flag=facts.get(first,"卡外" if first else "无异题号"),outside=outside)


def compare(xs):
    for x in xs:
        peers=[p for p in xs if p["query"]==x["query"] and p["id"]!=x["id"]]
        x.update(peers=len(peers),own_hit=int(x["first"] in x["facts"]),
                 peer_hits=sum(x["first"] in p["facts"] for p in peers))
        if x["first"] and peers:
            x["diff"]=x["own_hit"]-x["peer_hits"]/len(peers)
        else:
            x["diff"]=None
    selected=[x for x in xs if x["diff"] is not None]
    qset={x["query"] for x in selected}
    return dict(fit=len(xs),questions=len({x["query"] for x in xs}),
                any_number=sum(x["cited"] for x in xs),current=sum(x["current"] for x in xs),
                old_number=sum(bool(x["old"]) for x in xs),outside=sum(bool(x["outside"]) for x in xs),
                current_and_out=sum(x["current"] and bool(x["outside"]) for x in xs),
                first_flags=dict(Counter(x["first_flag"] for x in xs)),
                with_peers=sum(x["peers"]>0 for x in xs),
                eligible=len(selected),eligible_questions=len(qset),own_hits=sum(x["own_hit"] for x in selected),
                peer_equiv=sum(x["peer_hits"]/x["peers"] for x in selected),
                own_only=sum(x["own_hit"]==1 and not x["peer_hits"] for x in selected),
                person_mean=mean(x["diff"] for x in selected),
                question_mean=mean(mean(x["diff"] for x in selected if x["query"]==q) for q in sorted(qset)))


def run(out):
    out.mkdir(exist_ok=False)
    data=material()
    xs=[markers(i,r) for i,r in enumerate(data)]
    report=compare(xs)
    lines(out/"by_id.jsonl",xs)
    # Recount from raw strings, avoiding the extraction helper and fact map.
    import re
    raw=re.compile(r"\[(\d+)\]")
    for i,(x,d,n,y) in enumerate(data):
        citations=raw.findall(d["content"])
        assert citations==xs[i]["raw"]
        first=next((k for k in citations if k!=qid(x)),None)
        assert first==xs[i]["first"]
        if first is None:continue
        peer=[p for p,_,_,_ in data if p["id"]!=x["id"] and qid(p)==qid(x)]
        flag=lambda f:any(h.startswith("["+first+"]\n") for h in card(f)["可引用历史"])
        assert int(flag(x))==xs[i]["own_hit"] and len(peer)==xs[i]["peers"]
        assert sum(map(flag,peer))==xs[i]["peer_hits"]
    report.update(model="frozen 420 SFT draft",gpu=0,api=0,training=0,source=sha(__file__),output=sha(out/"by_id.jsonl"))
    dump(out/"verified.json",report)
    print(report)
