"""Audit change of units in 1101, disaggregate repeated text, and challenge the local rubric."""
from collections import Counter,defaultdict
import re
from itertools import combinations
from statistics import mean
from . import ROOT
from .ship import pin
from .score import BITS
from .deployment_score import MODELS, SEEDS, PAIRS, name
from ...tutor_repair.task import rows,read,write,add,digest

TOTAL=("ask","state","apply","subtract","conflict","none")
OLD1125=frozenset({96,165,195,311,373,494,539,596})

def read_total(path,ids):
    pairs=[line.split() for line in path.read_text("utf8").splitlines()]
    tags={int(k):v for k,v in pairs}
    assert len(tags)==len(pairs) and set(tags)==set(ids)
    assert not (set(tags.values())-set(TOTAL))
    return tags

def repeat_stats(block):
    assert len({t["i"] for t in block})==len(block)
    same_q=same_words=different_history=0
    for a,b in combinations(block,2):
        if a["q"]!=b["q"]:continue
        same_q+=1
        if a["draft"]==b["draft"]:
            same_words+=1
            if a["results"]!=b["results"]:different_history+=1
    unique=len({(t["q"],t["draft"]) for t in block})
    return dict(same_q=same_q,same_words=same_words,different_history=different_history,
       distinct=unique,duplicates=len(block)-unique)


def analyze(block):
    qb=defaultdict(list)
    for r in block:qb[r["q"]].append(r)
    total=Counter(t["handling"] for t in qb["1101"])
    assert sum(total.values())==6
    items=[t for t in block if t["other_question"]]
    q_other=sorted(set(qb)-{"1101"})
    loo={q:sum(t["pass_all"] for t in items if t["q"]!=q) for q in q_other}
    no_pair=[t for t in items if t["q"] not in {"3817","3261"}]
    ok=lambda t:t["pass_all"]==1
    mix=Counter()
    for row in items:
        if row["pass_all"]==0:
            mix[",".join(k for k in BITS if not row[k])]+=1
    return dict(handling={s:total[s] for s in TOTAL},
         conservation_valid=sum(t["pass_all"] for t in qb["1101"] if t["handling"] in ("ask","state")),
         first_check_valid=sum(t["pass_all"] for t in qb["1101"] if t["handling"]=="ask"),
         repeat=repeat_stats(items),repeat_same=repeat_stats(qb["1101"]),
         report=sum(t["report"] for t in items),without_1125=loo["1125"],without_3817=loo["3817"],
         no_first=sum(ok(t) for t in no_pair),n_no_first=len(no_pair),partial=sum(t["partial"] for t in items),
         reused_wrong=sum(t["old_rem"] for t in qb["1125"]),unlisted=sum(t["unlisted"] for t in items),
         wrongly_removed_1102=sum(t["num"] in {235,274} for t in qb["1102"]),pass_all=sum(map(ok,items)),
         balanced=mean(sum(map(ok,qb[q]))/len(qb[q]) for q in q_other),
         sensitivity=loo,failed_because=mix,
         issues={k:sum(not t[k] for t in items) for k in BITS},
         only={k:sum(t["bits"].count("0")==1 and not t[k] for t in items) for k in BITS},
         with_actions=Counter(t["action"] for t in items if ok(t)),
         first_citation_3817=Counter(next(iter(re.findall(r"\[(\d+)\]",r["draft"])),"none") for r in qb["3817"]),
         first_citation_3817_ok=Counter(next(iter(re.findall(r"\[(\d+)\]",r["draft"])),"none") for r in qb["3817"] if ok(r)))

def run(out,score,judge):
    receipt=read(pin(score,"receipt.json"))
    assert receipt["proof"]==digest(pin(judge,"complete.jsonl"))
    data=rows(pin(score,"samples.jsonl"))
    assert len(data)==884
    tags=read_total(ROOT/"转赠检查.tsv",{x["num"] for x in data if x["q"]=="1101"})
    summaries=read(pin(score,"summary.json"))
    assert {z["num"] for z in data if z["q"]=="1125"}>=OLD1125
    blocks=defaultdict(list)
    for v in data:
        s=v["draft"]
        assert v["bits"]=="".join(str(v[k]) for k in BITS)
        assert v["pass_all"]==int(v["bits"]=="111111")
        item=dict(**v,handling=tags.get(v["num"],""),partial=int(v["math_ok"] and v["fact_ok"] and v["complete"]),
            old_rem=int(v["num"] in OLD1125),report=int(bool(re.search("做[对错]了",s))),
            unlisted=int(any(k not in v["results"] for k in re.findall(r"\[(\d+)\]",s) if k!=v["q"])))
        if item["old_rem"]:assert v["q"]=="1125" and not v["math_ok"]
        blocks[v["label"]].append(item)
        add(out/"samples.jsonl",item)
    assert set(blocks)==set(receipt["models"])
    report={}
    for arm,items in blocks.items():
        assert len(items)==52==len({x["i"] for x in items})
        r=analyze(items)
        report[arm]=r
        prev=summaries["other"][arm]
        assert all(prev[k]==r[k] for k in ("pass_all","balanced"))
        assert prev["distinct"]==r["repeat"]["distinct"]
        for bit in BITS:assert prev[bit]+r["issues"][bit]==46
        assert sum(r["failed_because"].values())+r["pass_all"]==46
        assert len([t for t in items if not t["other_question"]])==6
    for pair,ref in PAIRS:
        for seed in SEEDS:
            a,b=(report[name(k,seed)] for k in (pair,ref))
            diff={q:a["sensitivity"][q]-b["sensitivity"][q] for q in a["sensitivity"]}
            add(out/"deltas.jsonl",dict(arm=pair,against=ref,seed=seed,leave_one_out=diff,
                 balanced=a["balanced"]-b["balanced"],partial=a["partial"]-b["partial"],
                 net=a["pass_all"]-b["pass_all"],skip_first_two=a["no_first"]-b["no_first"]))
    write(out/"results.json",report)
    write(out/"receipt.json",dict(analysis=digest(ROOT/"撤库读稿复核.md"),tags=digest(ROOT/"转赠检查.tsv"),
        n=len(data),people=52,labels=digest(pin(judge,"complete.jsonl")),scored=digest(pin(score,"samples.jsonl")),
        transfer=len(tags),steps=0,api=0))
    for k in receipt["models"]:
        r=report[k]
        print(k,r["pass_all"],r["partial"],r["no_first"],r["without_3817"],r["without_1125"],r["reused_wrong"],
              r["report"],*(r["handling"][c] for c in TOTAL),r["repeat"]["same_words"])
