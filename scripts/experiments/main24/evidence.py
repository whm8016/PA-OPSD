"""Account for visible citations and eligibility, without equating ids to correct tutoring."""
from collections import Counter
import math
import re
from statistics import mean
import sys

from ..dk_joint42 import card,header,qid
from ..dk_joint42.history import archive,examine
from ..education21.records import TABLE
from ..grounded42.links import registry,pick
from . import R, G, OLD, FIT, read, rows, sha, lines, dump
from . import baseline,fast


def citation_report(path):
    validated=baseline.retrieval()
    data=rows(baseline.RESP)
    evidence=archive(True)
    records=[]
    for a,(x,e) in zip(data,evidence,strict=True):
        assert a["id"]==x["id"] and not e["later"]
        for model,key in baseline.PAST.items():
            ref=validated[model][a["i"]-1]
            assert ref["id"]==x["id"]
            b=a[key]
            reply=b["content"]
            info=examine(x,e,reply)
            assert all(b["detail"][k]==v for k,v in info.items())
            valid=bool(info["n"]) and not info["outside"]
            c=ref["local"]
            records.append(dict(arm=model,i=a["i"],id=x["id"],code=ref["code"],
                cites=bool(info["n"]),all_visible=valid,outside=info["outside"],
                past_only=info["recoverable"],same_time=info["tied"],not_found=info["never"],
                visible_H=valid and bool(c["H"]),visible_K=valid and bool(c["K"]),
                visible_B=valid and bool(c["B"]),visible_grounded=valid and bool(c["grounded"]),
                cites_current=qid(x) in re.findall(r"[\[【]\s*([0-9]+)\s*[\]】]",reply)))
    lines(path/"id_check.jsonl",records)
    return {model:{key:sum(bool(x[key]) for x in records if x["arm"]==model)
                   for key in ("cites","all_visible","outside","past_only","same_time","not_found",
                               "visible_H","visible_K","visible_B","visible_grounded","cites_current")}
            for model in baseline.PAST}


def prior_weights(path):
    ref=read(R/"origin01/verified.json")
    assert ref["old"]==sha(OLD/"result/rollouts.jsonl")
    log=rows(OLD/"result/rollouts.jsonl")
    audit=[]
    for x,y in zip(log,rows(R/"origin01/rows.jsonl"),strict=True):
        assert x["id"]==y["id"]
        g=x["kl_gradient"]
        n=len(g)
        # dKL/dlogits changes by a deterministic scalar per position on an unchanged prefix.
        # The original norms were rounded by BF16. This is a reweighted estimate, not a new rollout.
        alt=[t*(n+16)/n/(3 if k<8 else 1) for k,t in enumerate(g)]
        assert math.isclose(sum(g[:8])/sum(g),y["old_direct_grad_norm_fraction"])
        audit.append(dict(i=y["i"],id=x["id"],n=n,old=sum(g[:8])/sum(g),equal=sum(alt[:8])/sum(alt),
                          head_factor=(n+16)/(3*n),rest_factor=(n+16)/n))
    lines(path/"first8.jsonl",audit)
    return dict(n=len(audit),old_grad=mean(x["old"] for x in audit),equal_grad_fixed_path=mean(x["equal"] for x in audit),
                original_weight=ref["avg_old_weight"],uniform_weight=ref["avg_new_on_same_paths"],
                first=ref["buckets"],greeting=ref["people_greeting"])


def links(path):
    """Compare the public trigger with known annotated pairs. Missing annotations are unknown."""
    fit=rows(FIT)
    old=archive(False)
    mapping=registry()
    table={x["question_id"]:x["cluster"] for x in rows(TABLE)}
    src=rows(fast.LOCKED/"donors.jsonl")
    ban={k for a in src for k in [a["q"],*a["old"]]}
    clusters={table[q] for q in ban}
    out=[]
    for x,(start,ev),y,m in zip(fit,old,rows(fast.LOCKED/"review.jsonl"),rows(fast.MATCHES),strict=True):
        assert x["id"]==y["id"]==m["id"]==start["id"] and x["public"]==start["public"]
        assert y["hits"]==fast.trigger(x)
        known=pick(x,ev,table,mapping)
        assert known==m["choices"]
        q=qid(x)
        oldq=[fast.past(v) for v in card(x)["可引用历史"]]
        assert set(y["supported"])=={i["old"] for i in known if i["success"]}
        same=sorted({v for v in [q,*oldq] if table[v] in clusters})
        assert not (y["cross"] and set([q,*oldq])&ban)
        out.append(dict(y,shared_template_ids=same,unshared=not same))
    lines(path/"eligibility.jsonl",out)
    groups={"all":out,"cross":[v for v in out if v["cross"]],"stricter":[v for v in out if v["unshared"]]}
    stats={}
    for name,ls in groups.items():
        stats[name]=dict(n=len(ls),questions=len({x["q"] for x in ls}),eligible=sum(x["triggered"] for x in ls),
            registered=sum(bool(x["supported"]) for x in ls),same_link=sum(x["precision_hit"] for x in ls),
            no_known_pair=sum(x["triggered"] and not x["supported"] for x in ls),
            other_pair=sum(x["triggered"] and bool(x["supported"]) and not x["precision_hit"] for x in ls),
            no_trigger=sum(not x["triggered"] and bool(x["supported"]) for x in ls))
    return stats


def main(tag):
    path=R/tag
    path.mkdir()
    citations=citation_report(path)
    grad=prior_weights(path)
    selected=links(path)
    dump(path/"verified.json",dict(citations=citations,grad=grad,selected=selected,api=0,updates=0,
        dev_reused=140,fit_reused=128,baseline=sha(baseline.DEST/"verified.json"),
        prior=sha(R/"origin01/verified.json"),experience=sha(fast.LOCKED/"locked.json"),
        files={p.name:sha(p) for p in sorted(path.glob("*.jsonl"))}))
    print("cited",citations["M2"],"gradient",grad["old_grad"],grad["equal_grad_fixed_path"])
    print("trigger",selected)


if __name__=="__main__":
    main(*sys.argv[1:])
