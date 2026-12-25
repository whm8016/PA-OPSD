"""Reconstruct public histories and identify training-card overlap before reading new replies."""
import re
import sys

from . import DEV, FIT, G, J, R, dump, lines, read, rows, sha, verify_plan
from ..dk_joint42 import header, qid, card
from ..dk_joint42 import state as replay
from ..grounded42 import cohort, compare
from ..dk_teacher128.evidence import raw


def cohorts():
    plan=verify_plan()
    old=read(J/"state01/summary.json")
    data=cohort.check()
    assert data["legacy"]==sha(J/"state01/summary.json")
    records={}
    for key,p,fn in [("train",FIT,"sft_legacy.jsonl"),("dev",DEV,"dev_prompts.jsonl")]:
        src=raw/fn
        assert old["source"][key]==sha(src)==read(raw/"manifest.json")["files"][fn]
        pool={x["sample_id"]:x for x in rows(src)}
        items=rows(p)
        expected=J/"state01"/(key+".jsonl")
        assert sha(expected)==old["saved"][key]
        assert [x["id"] for x in items]==plan["dev" if key=="dev" else "fit"]
        history=[]
        for i,r in enumerate(items,1):
            h=replay.state(r,pool[r["id"]],i,key=="train")
            assert h["strict"]+h["tied"]==199
            assert len(card(r)["可引用历史"])==h["visible"]
            history.append(h)
        assert history==rows(expected)
        stats=replay.summarize(history)
        stats["visible_counts"]={str(k):v for k,v in stats["visible_counts"].items()}
        assert stats==old[key]
        records[key]=dict(stats,visible=sum(x["visible"] for x in history),source=sha(src),saved=sha(expected))
    return data,records


def classify(dev,info):
    training=info["groups"]
    a,b=training["pool"],training["fit"]
    assert len(dev)==140 and a["n"]==420 and b["n"]==128
    assert not any(c[k] for c in (a,b) for k in ("same_q","same_student","no_time"))
    hold=compare.groups(dev,info)[1]["strict_exposure"]
    values=[]
    for i,x in enumerate(dev,1):
        seen=dict(same_self=i in info["dev_repeat"],
                  training_stem=i in a["same_template"] or i in b["same_template"],
                  pool_history=i in a["dev_in_card"],fit_history=i in b["dev_in_card"],
                  pool_history_stem=i in a["dev_template_in_card"],fit_history_stem=i in b["dev_template_in_card"])
        good=not any(seen.values())
        assert good==bool(hold[i-1])
        values.append(dict(i=i,id=x["id"],q=qid(x),text="image_" not in header(x),**seen,strict=good))
    return values


def run(tag):
    assert re.fullmatch(r"boundary[0-9]{2}",tag)
    dest=R/tag
    dest.mkdir()
    data,streams=cohorts()
    people=classify(rows(DEV),data)
    lines(dest/"overlap.jsonl",people)
    groups={}
    for key in ("all","same_self","training_stem","pool_history","fit_history","pool_history_stem",
                "fit_history_stem","strict"):
        b=[x for x in people if key=="all" or x[key]]
        groups[key]=dict(n=len(b),text=sum(r["text"] for r in b),
                         questions=len({r["q"] for r in b}),text_questions=len({r["q"] for r in b if r["text"]}))
    assert groups["strict"]==dict(n=72,text=47,questions=58,text_questions=41)
    assert data["changed_from_pool"]==[43]
    dump(dest/"verified.json",dict(plan=sha(R/"plan.json"),rule=sha(R/"补充核对.md"),
        train=sha(FIT),dev=sha(DEV),exposure=sha(G/"targets/exposure.json"),original=sha(J/"state01/summary.json"),
        rows=sha(dest/"overlap.jsonl"),streams=streams,groups=groups,original_card_diff=[43],sealed=False,api=0))
    print(groups,flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])
