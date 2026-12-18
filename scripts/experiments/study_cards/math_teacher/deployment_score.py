"""Paired held-person counts by question and seed. No hypothesis testing on repeated drafts."""
from collections import Counter,defaultdict
import re
from statistics import mean
from . import ROOT
from .ship import pin
from .score import BITS
from .mechanism import TRAIN
from .blind import key
from ...tutor_repair.task import add,write,read,rows,digest
MODELS=("g1_ce","g1_fixed","g1_live","g2_ce","g2_fixed","g2_live","g2_sham","g2_updated")
SEEDS=("42","314")
PAIRS=(("g1_ce","base"),("g1_fixed","g1_ce"),("g1_live","g1_fixed"),("g1_live","g1_ce"),
    ("g1_live","base"),("g1_fixed","base"),("g2_ce","g1_ce"),("g2_fixed","g1_fixed"),("g2_live","g1_live"),
    ("g2_fixed","g2_ce"),("g2_live","g2_fixed"),("g2_live","g2_ce"),("g2_sham","g2_live"),
    ("g2_updated","g2_sham"),("g2_updated","g2_live"),("g2_updated","g1_live"),
    ("g2_updated","base"),("g2_ce","base"),("g2_live","base"),("g2_fixed","base"))
METRICS=("pass_all","strict",*BITS,"copied","cites_anchor","explicit_old","training_id_elsewhere","cap","asked_total")
def name(arm,seed):
    return arm if arm=="base" else f"{arm}_{seed}"

def group(t):
    yield "all"
    yield t["q"]
    s="other" if t["other_question"] else "same"
    yield s
    yield s+("_adapted" if t["live3"] else "_unadapted")
    if t["other_question"] and t["q"]!="2288":yield "other_nonparallel"
    if t["q"] in ("1120","1125","2288"):yield "division"
    if t["q"]=="1102":yield "difference"
    if t["q"] in ("3817","3261"):yield "first_panel"

def annotate(x,p):
    answer=p["draft"]
    q=x["q"]
    ids=set(re.findall(r"\[(\d+)\]",answer))-{q}
    leaks=ids&{"1101","1104","2286","2291"}-set(x["results"])
    hit=p["bits"]=="111111"
    avoid=bool(re.search(r"当时.{0,7}怎[么样]|当时.{0,7}如何",answer)) or "十分之一" in answer or "1/10" in answer
    assert key(q,x["content"],x["results"])==key(p["q"],p["draft"],p["visible"])
    assert x["ended"]==p["ended"]
    assert x["ended"] or p["bits"][5]=="0"
    return {**{k:v for k,v in x.items() if k not in ("content","prompt","tokens")},**p,
       **dict(zip(BITS,map(int,p["bits"]),strict=True)), "pass_all":int(hit),"strict":int(hit and not avoid),
       "cap":int(not x["ended"]),"copied":int(answer.startswith(x["excerpt"])),
       "asked_total":int(q=="1101" and p["action"]=="conserve"),"cites_anchor":int(x["anchor"] in ids),
       "explicit_old":int(bool(ids&set(x["results"]))),"training_id_elsewhere":int(bool(leaks))}

def compare(a,b,k="pass_all"):
    assert a.keys()==b.keys() and a
    u={i for i in a if a[i][k]}
    v={i for i in b if b[i][k]}
    for i,t in a.items():
        assert all(t[f]==b[i][f] for f in ("i","q","results","anchor","live3","prediction","batch","pad"))
    return dict(n=len(a),metric=k,left=len(u),right=len(v),gain=len(u-v),loss=len(v-u),both=len(u&v),
                neither=len(a)-len(u|v),plus=sorted(u-v),minus=sorted(v-u),same_text=sum(a[i]["draft"]==b[i]["draft"] for i in a))
def summarize(a):
    t=list(a.values())
    by_q=defaultdict(list)
    for x in t:by_q[x["q"]].append(x)
    return dict(n=len(t),**{f:sum(x[f] for x in t) for f in METRICS},length=mean(x["n"] for x in t),
        blank=sum(not x["draft"].strip() for x in t),distinct=len(set((x["q"],x["draft"]) for x in t)),
        balanced=mean(mean(x["pass_all"] for x in group) for group in by_q.values()),
        actions=Counter(x["action"] for x in t))

def run(out,judge):
    checks=read(pin(judge,"check.json"))
    assert not checks["similar_diff"] and not checks["previous_diff"]
    parent=checks["parent"]
    blind=read(pin(parent,"receipt.json"))
    assert blind["labels"]==digest(pin(parent,"paper.jsonl")) and blind["mapping"]==digest(pin(parent,"key.jsonl"))
    originals={}
    identical={}
    seen=set()
    for stage,h in blind["cases"].items():
        assert h==digest(pin(stage,"samples.jsonl"))
        for x in rows(pin(stage,"samples.jsonl")):
            i=x["i"]
            assert i not in TRAIN and (x["label"],i) not in originals
            assert x["other_question"]==(x["q"] not in {"2291","1101"})
            assert x["prompt"]==identical.setdefault(i,x["prompt"])
            originals[x["label"],i]=x
    arms=["base"]+[name(a,k) for k in SEEDS for a in MODELS]
    assert set(arm for arm,i in originals)==set(arms)
    assert len(identical)==52 and len(originals)==884==blind["n"]
    records=defaultdict(lambda:defaultdict(dict))
    for p,z in zip(rows(pin(judge,"complete.jsonl")),rows(pin(parent,"key.jsonl")),strict=True):
        assert p["num"]==z["num"]
        for ref in z["links"]:
            i=ref["i"]; label=ref["label"]
            x=originals.pop((label,i))
            t=annotate(x,p)
            add(out/"samples.jsonl",t)
            for g in group(t):
                assert i not in records[g][label]
                records[g][label][i]=t
    assert not originals
    assert len(records["other"]["base"])==46 and len(records["same"]["base"])==6
    summaries={}
    stable=[]
    for g,b in records.items():
        assert set(arms)==set(b)
        summaries[g]={k:summarize(b[k]) for k in arms}
        for a,c in PAIRS:
            overlaps=[]
            for seed in SEEDS:
                x,y=b[name(a,seed)],b[name(c,seed)]
                for metric in METRICS:
                    pair=compare(x,y,metric)
                    add(out/"contrasts.jsonl",dict(group=g,arm=a,reference=c,seed=seed,**pair))
                    if metric=="pass_all":overlaps.append(pair)
            values={event:sorted(set(overlaps[0][event])&set(overlaps[1][event])) for event in ("plus","minus")}
            stable.append(dict(group=g,arm=a,reference=c,net=[t["gain"]-t["loss"] for t in overlaps],**values))
        for a in MODELS:
            add(out/"seeds.jsonl",dict(group=g,arm=a,**compare(b[name(a,"42")],b[name(a,"314")])))
    write(out/"summary.json",summaries)
    write(out/"both_seeds.json",stable)
    write(out/"receipt.json",dict(n=884,people=52,other=46,models=arms,api=0,steps=0,proof=digest(pin(judge,"complete.jsonl")),
                 plan=digest(ROOT/"撤去提示后的核验.md"),criteria=digest(ROOT/"读稿说明.md"),inputs=blind["cases"]))
    for k in arms:print(k,*(summaries[g][k]["pass_all"] for g in ("other","same","other_nonparallel","other_unadapted")))
