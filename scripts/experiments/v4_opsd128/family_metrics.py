"""CPU-only reductions on next-token mass. Event and person denominators remain visible."""
from collections import Counter
import math
from statistics import mean
from . import probe_compare as pc
from .dev_readout_verify import contrast


RULES=("single","main","extended","positive")
MEANS=("p_right","p_wrong_one","p_wrong_merged","p_wrong","p_error","p_correct","p_over_one",
       "p_over_merged","p_over","p_other","p_rest","single","main","extended","positive")
TOP={32664:"right",28726:"wrong",106670:"wrong",32100:"error",38182:"over",
     102346:"over",88991:"correct",105045:"correct"}


def sign(v):
    return "right" if v>0 else "wrong" if v<0 else "tie"


def readout(r,names):
    """No normalizing within the compared alternatives. Compare to the two-token legacy rule."""
    p,q,w,e,o,a,c,t=r["probs"][:8]
    wrong=math.fsum([q,w])
    correct=math.fsum([c,t])
    over=math.fsum([o,a])
    best=r["top_ids"][0]
    v=dict(p_right=p,p_wrong_one=q,p_wrong_merged=w,p_wrong=wrong,
           p_error=e,p_correct=correct,p_over_one=o,p_over_merged=a,p_over=over,
           p_other=1-p-wrong,p_rest=1-math.fsum((p,q,w,e,o,a,c,t)),
           single=p-q,main=p-wrong,extended=p-math.fsum([q,w,e]),
           positive=math.fsum([p,c,t])-wrong,top_id=best,top=names[str(best)],
           top_p=r["top_probs"][0],top_ties=r["top_ties"],
           top_class="tie" if r["top_ties"]>1 else TOP.get(best,"other"))
    assert v["p_rest"]>=-1e-9 and v["p_other"]>=-1e-9
    assert sign(r["logits"][0]-r["logits"][1])==sign(v["single"])
    return v


def aggregate(values):
    assert values
    top_counts=Counter(x["top_class"] for x in values)
    transitions=Counter(sign(x["single"])+"_to_"+sign(x["main"]) for x in values)
    assert sum(top_counts.values())==sum(transitions.values())==len(values)
    return dict(n=len(values),**{k:mean(x[k] for x in values) for k in MEANS},
        prefer_right=sum(x["main"]>0 for x in values),prefer_wrong=sum(x["main"]<0 for x in values),
        tie=sum(x["main"]==0 for x in values),main_top=top_counts,
        top_tokens=Counter(x["top"] if x["top_ties"]==1 else "[并列]" for x in values),
        single_to_main=transitions,changed=sum(sign(x["main"])!=sign(x["single"]) for x in values),
        preference={rule:Counter(sign(x[rule]) for x in values) for rule in RULES})


def describe(events,arms,draws=10000):
    assert events and len({pc.key(x) for x in events})==len(events)
    assert all(x[a]==x["scores"][a]["main"] for x in events for a in arms)
    people={x["index"] for x in events}
    report=dict(n=len(events),people=len(people),
        arms={a:pc.arm_stats(events,a) for a in arms},
        overall={a:aggregate([x["scores"][a] for x in events]) for a in arms},
        by_result={})
    for outcome in (False,True):
        data=[x for x in events if x["right"]==outcome]
        report["by_result"]["right" if outcome else "wrong"]=dict(
            n=len(data),people=len({x["index"] for x in data}),
            arms={a:aggregate([x["scores"][a] for x in data]) for a in arms},
            E_minus={a:contrast(data,a,draws) for a in arms if a!="E"})
    pairs=pc.paired(events,arms)
    same=[x for x in pairs if x["same_diagnosis"]]
    report["pairs"]=pc.pair_stats(pairs,arms)
    report["same_diagnosis"]=pc.pair_stats(same,arms)
    return report,pairs


def panel(events,arms,task,draws=10000):
    strict=[x for x in events if x["clear"]]
    all_rows,pairs=describe(events,arms,draws)
    clear,clear_pairs=describe(strict,arms,draws)
    group=dict(all=all_rows,clear=clear,
        flags={k:sum(x[k] for x in events) for k in
               ("same_time","image","stem_cut","ambiguous","matches_current","option_removed","clear")})
    assert len(pairs)==38
    if task=="natural":
        assert (len(events),len(strict),len(clear_pairs))==(450,214,20)
        assert all_rows["same_diagnosis"]["n"]==24
        # These records are selected for a note. They do not define a randomized contrast.
        group["note"]={}
        for repeated in (False,True):
            subset=[x for x in events if x["note_repeats_outcome"]==repeated]
            group["note"]["repeated" if repeated else "other"]=dict(
                n=len(subset),people=len({x["index"] for x in subset}),
                arms={a:pc.arm_stats(subset,a) for a in arms})
    else:
        assert task=="dev" and (len(events),len(strict),len(clear_pairs))==(522,281,21)
        assert all_rows["same_diagnosis"]["n"]==18
    return group,pairs,clear_pairs
