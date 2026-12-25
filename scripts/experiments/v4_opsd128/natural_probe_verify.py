"""CPU verification. Rebuild all four prompts, their suffixes, coverage, and score links."""
import argparse
import csv
import math
from pathlib import Path
from collections import Counter
from statistics import mean
from . import probe, probe_compare as pc, natural_probe as n
from ..tutor_evolve20.lesson import prompt,encode


def check_cache(scores, records, mode, batches):
    if mode=="full":
        assert records==[]
        return dict(n=0,method="Full-sequence forward")
    assert mode=="cache"
    expected = []
    for b in batches[::10]:
        expected.extend(b[j] for j in sorted({0,len(b)//3,2*len(b)//3,len(b)-1}))
    assert [tuple(r["key"]) for r in records] == expected
    diffs, margins, changes = [],[],[]
    for r in records:
        k = tuple(r["key"])
        assert r["cached"] == scores[k]
        u,v = [pc.compare_logits(r[t]) for t in ("cached","direct")]
        diffs.extend(abs(x-y) for x,y in zip(r["cached"],r["direct"],strict=True))
        margins.append(abs(u-v))
        if (u>0)-(u<0) != (v>0)-(v<0):
            changes.append(dict(key=k, cache=u, full=v))
    return dict(n=len(records),max_single_logit_difference=max(diffs),max_margin_difference=max(margins),
                mean_margin_difference=mean(margins),sign_or_tie_changes=changes)


def replay(prompts,suffixes,links,mode,records,checks):
    batches=n.schedule(prompts,suffixes,links,mode)
    expected=[(j,k) for j,b in enumerate(batches) for k in b]
    assert len(records)==len(expected)==len(links)
    scores={}
    linked={}
    for (j,k),r in zip(expected,records,strict=True):
        assert j==r["batch"] and k==(r["chat"],r["suffix"]) and k not in scores
        assert r["links"]==links[k]
        seq=prompts[k[0]]+suffixes[k[1]]
        assert r["tokens"]==n.bind(seq) and r["length"]==len(seq)<32768
        scores[k]=r["logits"]
        margin=pc.compare_logits(scores[k])
        assert math.isfinite(margin)
        for link in r["links"]:
            t=tuple(link)
            assert t not in linked
            linked[t]=margin
    audit=check_cache(scores,checks,mode,batches)
    return linked,audit


def transitions(events, first, last):
    def name(x):
        return "hit" if x>0 else "miss" if x<0 else "tie"
    return Counter(name(x[first]*(1 if x["right"] else -1))+"_to_"+
                   name(x[last]*(1 if x["right"] else -1)) for x in events)


def inventory(fit):
    assert n.digest(fit)==n.FIT and n.digest(pc.PUBLIC)==pc.PUBLIC_SHA and n.digest(pc.EVIDENCE)==pc.EVIDENCE_SHA
    data=n.rows(fit)
    metadata=n.events(data)
    tests=pc.card_rows(fit, probe.cases,n.rows)
    assert tests.keys()==metadata.keys()
    for k,t in tests.items():
        assert t["old"]==metadata[k]["old"] and t["id"]==metadata[k]["id"]
        t.pop("chat_hash")
        t.update(metadata[k])
    p,s,links=n.build(data,prompt,encode)
    assert (len(p),len(s),len(links))==(498,265,1734)
    assert sum(len(t) for t in links.values())==1800
    assert {tuple(x) for a in links.values() for x in a}=={(*k,arm) for k in tests for arm in n.ARMS}
    assert all(v["prefix"].endswith("你当时答") and v["old"] not in v["prefix"] for v in metadata.values())
    return p,s,links,tests


def verify(job,out):
    assert __debug__
    folder=job/"result"
    root=job.parent
    fit=root/"materials03/fit.jsonl"
    p,s,links,tests=inventory(fit)
    done=pc.read(folder/"done.json")
    expected=dict(n=128,events=450,scored=1800,unique_scores=len(links),arms=n.ARMS,
        prompts=len(p),suffixes=len(s),base=n.BASE,panel=n.PANEL,adapter=n.WEIGHT,
        fit=n.FIT,labels=n.LABELS,api=0,updates=0,frozen=True,seed=42,script=n.digest(Path(n.__file__)))
    assert all(done[k]==v for k,v in expected.items())
    mode=done["mode"]
    files=pc.read(job/"config.json")["files"]
    assert n.digest(job/"return.tgz")==pc.read(job/"transfer.json")["sha"]
    assert files["natural_probe.py"]==expected["script"] and files["probe.py"]==n.digest(Path(probe.__file__))
    assert files["fit.jsonl"]==n.FIT
    assert done["files"]=={k:n.digest(folder/k) for k in ("tokens.json","scores.jsonl","checks.json")}
    assert pc.read(folder/"tokens.json")==dict(prompts=p,suffixes=s)
    margins,audit=replay(p,s,links,mode,n.rows(folder/"scores.jsonl"),pc.read(folder/"checks.json"))
    assert len(margins)==1800
    n.write(out/"cache_check.json",audit)
    if mode=="cache":
        # BF16 is discrete. Keep all sign/tie changes, and stop on large replay errors.
        assert audit["max_single_logit_difference"]<=.75 and audit["max_margin_difference"]<=1., audit
    previous=root/"probeAudit03"
    prior=pc.read(previous/"verified.json")
    assert n.digest(previous/"events.csv")==prior["files"]["events.csv"]
    with (previous/"events.csv").open(encoding="utf-8-sig") as f:
        prev={(int(x["index"]),int(x["pos"])):x for x in csv.DictReader(f)}
    assert prev.keys()==tests.keys()
    for k,t in tests.items():
        assert all(str(t[z])==prev[k][z] for z in ("id","old","current","source","right","diagnosis","same_second"))
        for a in n.ARMS:
            t[a]=margins[*k,a]
        for a in "BE":
            t["number_"+a]=float(prev[k][a])
    all_rows=list(tests.values())
    pairs=pc.paired(all_rows,n.ARMS)
    same=[x for x in pairs if x["same_diagnosis"]]
    assert (len(pairs),len(same))==(38,24)
    pc.csvout(out/"events.csv",all_rows)
    pc.csvout(out/"pairs.csv",pairs)
    groups={
        "all":all_rows,
        "unambiguous":[x for x in all_rows if not x["ambiguous"]],
        "no_image_placeholder":[x for x in all_rows if not x["image"]],
        "unambiguous_text_only":[x for x in all_rows if not x["image"] and not x["ambiguous"]],
        "unambiguous_text_earlier":[x for x in all_rows if not (x["image"] or x["ambiguous"] or x["same_second"])],
        "with_image_placeholder":[x for x in all_rows if x["image"]],
        "same_second":[x for x in all_rows if x["same_second"]],
        "strictly_earlier":[x for x in all_rows if not x["same_second"]],
        "repeated_in_note":[x for x in all_rows if x["note_repeats_outcome"]],
        "not_repeated_in_note":[x for x in all_rows if not x["note_repeats_outcome"]],
    }
    summary={}
    for name,group in groups.items():
        summary[name]={arm:pc.arm_stats(group,arm) for arm in [*n.ARMS,"number_B","number_E"]}
        summary[name]["paired_changes"]={f"{a}_to_{b}":transitions(group,a,b)
            for a,b in (("B","C"),("B","D"),("B","E"),("number_B","B"),("number_E","E"))}
        summary[name]["near_zero_abs_le_025"]={arm:sum(abs(x[arm])<=.25 for x in group) for arm in n.ARMS}
    assert all(summary["all"]["number_"+arm]==prior["summary"]["all"][arm] for arm in "BE")
    assert all(summary["all"][arm]["events"]==450 for arm in n.ARMS)
    fields=("image","option_removed","stem_cut","ambiguous","same_second","note_repeats_outcome")
    n.write(out/"verified.json",dict(receipt=done,cache=audit,summary=summary,events=450,n=128,
        flags={k:sum(x[k] for x in all_rows) for k in fields},
        pairs=pc.pair_stats(pairs,n.ARMS), same_diagnosis=pc.pair_stats(same,n.ARMS),
        files={p.name:n.digest(p) for p in out.glob("*.csv")},api=0,updates=0,
        limitation="Forced next-token preference after quoting the stem. No natural response, "
                   "training gain or Content score measured. Ties count against strict hits. "
                   "Numbered probe differed in wording and size of inference batches."))
    for arm in n.ARMS:
        print(arm,summary["all"][arm],flush=True)
    print("Cache replay",audit,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path,help="An empty output directory or one created by silent.py")
    parser.add_argument("job",help="The sibling GPU job name including _gpu")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    n.write(args.out/"config.json",dict(job=args.job,entry=n.digest(Path(__file__)),
        probe=n.digest(Path(n.__file__)),compare=n.digest(Path(pc.__file__)),api=0,gpu=0))
    verify(args.out.parent/args.job,args.out)
