"""Post-training audit of the unchanged demonstrations and the actual KL positions."""
from collections import Counter
from statistics import mean, median
import re
import sys

from . import FIT, J, OLD, R, START, TEACHER, dump, lines, read, rows, sha
from . import attest, feedback, window
from ..tutor_harness20.design import tokenizer


def area(size,span,multiplier):
    i,j=span
    assert 0<=i<j<=size and multiplier in (1,3)
    front=max(0,min(j,8)-i)
    assert multiplier==1 or (i==0 and j==size)
    return front*multiplier/(j-i+front*(multiplier-1))


def prefix(a,b):
    for j,(s,t) in enumerate(zip(a,b)):
        if s!=t:
            return j
    return min(len(a),len(b))


def one(n,item,mark,row,mode,old,tok):
    assert item["id"]==row["id"]==mark["id"]==old["id"]
    assert mark["i"]==n
    assert row["gold"]==old["gold"] and row["keep"]==old["keep"] and row["weight"]==old["weight"]
    assert row["prompt"]==old["prompt"]
    assert (row["teacher"]!=old["teacher"])==(mode in ("feedback","local") and bool(mark["markers"]))
    seq=row["tokens"]
    # Raw training text includes EOS. The local Rust tokenizer's default drops it.
    text=tok.decode(seq,skip_special_tokens=False)
    assert text==row["response"]
    full=len(seq)
    hits=window.find_matches(item,text)
    located=window.locate(item,seq,tok)
    assert (located is not None)==bool(hits)
    if mode!="historical":
        assert row["match"]==(located if mode in ("feedback","local") else None)
    chosen=mode=="local" and located is not None
    span=[located["start"],located["end"]] if chosen else [0,full]
    assert span==row.get("kl_range",[0,full])
    i,j=span
    kl=row["kl_gradient"]
    assert len(kl)==full and not any(kl[:i]+kl[j:])
    assert all(x>0 for x in row["ce_gradient"]) and all(x>0 for x in kl[i:j])
    causes=[m["kind"] for m in mark["markers"]]
    return dict(i=n,id=row["id"],q=mark["q"],group=mode,length=full,ce=len(row["gold"]),
        head_weight=area(full,span,3 if mode=="historical" else 1),head_norm=sum(kl[:8])/sum(kl),
        selected=j-i,span=span,local=chosen,relative=full/(j-i),kinds=causes,
        first=located["kind"] if located else None,match=located,all_kinds=[x[2] for x in hits],
        route=located["how"] if located else None,first8_same=seq[:8]==old["tokens"][:8],
        exact=seq==old["tokens"],common=prefix(seq,old["tokens"]),greeting=text.startswith("小同学，"),
        open=not set(seq)&{151643,151645},ce_shared=prefix(seq,row["gold"]))


def describe(z):
    viewed=[x for x in z if x["first"]]
    local=[x for x in z if x["local"]]
    ratios=[x["relative"] for x in local]
    observed=[x["selected"] for x in local]
    return dict(n=len(z),ce=sum(x["ce"] for x in z),tokens=sum(x["length"] for x in z),
        kl=sum(x["selected"] for x in z),matched=len(viewed),history_first=sum(x["first"]!="数学" for x in viewed),
        math_later=sum("数学" in x["all_kinds"][1:] for x in viewed),
        math_first=sum(x["first"]=="数学" for x in viewed),modes=dict(Counter(x["route"] for x in viewed)),
        matched_marked_math=sum("数学" in x["kinds"] for x in viewed),
        no_note=sum(not x["kinds"] for x in z),no_trigger_with_note=sum(bool(x["kinds"]) and not x["first"] for x in z),
        mean_first_weight=mean(x["head_weight"] for x in z),mean_first_grad=mean(x["head_norm"] for x in z),
        exact_old=sum(x["exact"] for x in z),same8=sum(x["first8_same"] for x in z),
        greeting=sum(x["greeting"] for x in z),not_stopped=sum(x["open"] for x in z),
        ce_prefix_med=median(x["ce_shared"] for x in z),ce_first_diff=sum(x["ce_shared"]==0 for x in z),
        localized=len(ratios),local_positions=sum(observed),local_lengths=span_stats(observed),
        relative_coefficients=span_stats(ratios),max_i=[x["i"] for x in local if x["relative"]==max(ratios)])


def span_stats(vals):
    if not vals:
        return None
    return dict(low=min(vals),median=median(vals),high=max(vals))


def compare_old(equal):
    # This is the archived B02 trajectory. Do not manufacture a second training run.
    first=read(equal/"verified.json")["legacy_gradient_ratios"]
    assert len(first)==8
    x=rows(equal/"result/rollouts.jsonl")
    y=rows(OLD/"result/rollouts.jsonl")
    checks=[]
    for a,b in zip(x[:4],y[:4],strict=True):
        checks.append(attest.ratios(a,dict(b,kl_range=[0,len(b["tokens"])]),"equal"))
    ratios=[r for src in checks for r in src["ratios"]]
    for a,b in zip(first,ratios,strict=True):
        assert a["observed"]==b["ratio"] and a["expected"]==b["expect"]
    pilot=equal.parent/equal.name.replace("_fit","_smoke")
    before=rows(pilot/"result/before.jsonl")
    assert [v["tokens"] for v in before]==[v["tokens"] for v in rows(J/"baseline.jsonl")[:4]]
    assert read(equal/"result/step1.json")["weights_sha256"]!=read(OLD/"result/step1.json")["weights_sha256"]
    return dict(first=checks,old=sha(OLD/"verified.json"),old_step1=sha(OLD/"result/step1.json"),
                old_card=read(OLD/"launched.json")["command"].split("experiment-GPU-")[1].split(".lock")[0],
                equal_step1=sha(equal/"result/step1.json"),max_error=max(v["error"] for v in ratios),
                same_prompts=4,same_samples=4,same_prior_public=4,formal_extra_updates=0)


def run(tag,training):
    assert re.fullmatch("signals[0-9]{2}",tag) and re.fullmatch("traincheck[0-9]{2}",training)
    d=R/tag
    d.mkdir()
    cfg=read(R/training/"verified.json")
    note=feedback.checked()
    actual={k:R/v["run"] for k,v in cfg["groups"].items()}
    assert set(actual)=={"equal","feedback","local"}
    assert set(cfg["anchors"])=={"feedback_equal","local_feedback"}
    old=rows(OLD/"result/rollouts.jsonl")
    annotated=rows(feedback.F/"train.jsonl")
    markers=rows(feedback.F/"review.jsonl")
    assert sha(FIT)==sha(OLD/"payload/fit.jsonl")
    assert sha(OLD/"result/rollouts.jsonl")==read(R/"origin01/verified.json")["old"]
    table={}
    all_items=[]
    tok=tokenizer()
    for k,path in {"historical":OLD,**actual}.items():
        v=read(path/"verified.json")
        assert v["teacher"]==TEACHER and v["start"]==START and v["steps"]==32
        data=rows(path/"result/rollouts.jsonl")
        assert len(data)==128
        section=[one(i,item,mark,r,k,t,tok) for i,(item,mark,r,t) in enumerate(zip(
            annotated,markers,data,old,strict=True),1)]
        s=describe(section)
        assert s["ce"]==22570 and s["no_note"]==49
        if k!="historical":
            ref=cfg["groups"][k]
            assert ref["verified"]==sha(path/"verified.json")
            assert s["kl"]==ref["selected"] and s["tokens"]==ref["tokens"]
            if k in ("feedback","local"):
                assert s["matched"]==ref["triggered"]
            if k=="local":
                assert s["local_positions"]==ref["segment_tokens"]
        else:
            assert s["matched"]==79 and s["math_first"]==16 and s["tokens"]==21581
        table[k]=s
        all_items+=section
    ratios=compare_old(actual["equal"])
    lines(d/"positions.jsonl",all_items)
    assert len(all_items)==512
    dump(d/"verified.json",dict(groups=table,prior_check=ratios,positions=sha(d/"positions.jsonl"),
        teacher=TEACHER,student=START,notes=note["review"],source=sha(__file__),api=0,
        training=sha(R/training/"verified.json")))
    print({k:(v["tokens"],v["kl"],v["localized"]) for k,v in table.items()})


if __name__=="__main__":
    run(*sys.argv[1:])
