"""After labels are locked, contrast outcomes and count distinct forms of evidence failure."""
from pathlib import Path
import re
import sys

from . import G, R, DEV, FIT, read, rows, lines, sha, dump, verify_plan
from . import baseline, fast, readout
from ..dk_joint42.history import archive, examine


DEV_PAIRS=(("M2u","M2b"),("M3","M2u"),("M4","M3"),("M4","M2u"),("M2u","M1b"),
           ("M1b","M0b"),("M2b","M1b"),("M3","M1b"),("M4","M1b"),("M2u","M0b"))
TRIAL_PAIRS=(("lesson","public"),("lesson","general"),("general","public"))
BOUND=R/"boundary01"
IDS=R/"evidence01"


def collect(d):
    info=read(d/"verified.json")
    binding,_=readout.material(d)
    assert info["source"]==sha(d/"binding.json") and info["lock"]==sha(d/"lock.json")
    data=readout.audit(d)
    dev=binding["mode"]=="dev"
    assert set(data)==({"M0b","M1b","M2b","M2u","M3","M4"} if dev else set(fast.ORDER))
    full=rows(DEV if dev else FIT)
    records=archive(dev)
    rec=[]
    for k,z in data.items():
        assert sha(d/(k+".jsonl"))==info["hashes"][k]
        assert baseline.counts(z)==info["results"][k]
        pre=Path(binding["paths"][k])
        for m,v,panel,(x,ev) in zip(z,rows(pre),full,records,strict=True):
            assert m["id"]==v["id"]==x["id"]==panel["id"] and panel["public"]==x["public"]
            facts=examine(x,ev,v["content"])
            ok=bool(facts["n"]) and not facts["outside"]
            f=m["local"]
            assert bool(f["outside"])==bool(facts["outside"])
            assert bool(f["cites"])==bool(facts["n"])
            assert set(facts["outside"])==set(facts["recoverable"]+facts["tied"]+facts["never"])
            assert (m["cause"]!="-")==bool(f["M"])
            stopped=bool(set(v["tokens"])&{151643,151645})
            assert f["cap"]==int(len(v["tokens"])==192)
            m["features"]=dict(visible=ok,recovered=bool(facts["recoverable"]),tied=bool(facts["tied"]),
                    absent=bool(facts["never"]),visible_H=ok and bool(f["H"]),visible_O=ok and bool(f["O"]),
                    visible_K=ok and bool(f["K"]),visible_B=ok and bool(f["B"]),
                    visible_grounded=ok and bool(f["grounded"]),visible_risk=ok and bool(f["assertion"]),
                    greeting=v["content"].startswith("小同学，"),end=stopped,open=not stopped,
                    words=len(v["tokens"]),body=sha_text(v["content"]))
            rec.append(dict(i=m["i"],q=m["q"],arm=k,code=m["code"],cause=m["cause"],
                            image=m["image"],**m["features"],**{key:facts[key] for key in
                               ("outside","recoverable","never","wrong_only")}))
    return data,rec


def sha_text(body):
    import hashlib
    return hashlib.sha256(body.encode("utf8")).hexdigest()


def report(people):
    r=baseline.counts(people)
    types={k:sum(x["cause"]==k for x in people) for k in ("A","R","C")}
    assert sum(types.values())==r["counts"]["M"]
    features={k:sum(int(x["features"][k]) for x in people)
              for k in people[0]["features"] if k!="body"}
    assert r["counts"]["cites"]==features["visible"]+r["counts"]["outside"]
    assert features["open"]+features["end"]==len(people)
    features["mean_tokens"]=features.pop("words")/len(people)
    return dict(r,causes=types,extra=features)


def flow(a,b):
    """Count per-student transitions from b to a. 'Not wrong' does not imply a useful hint."""
    changes={k:[] for k in ("math_to_step","step_to_math","math_to_other","other_to_math",
                            "new_link","lost_link","new_risk","removed_risk","closed_to_open",
                            "open_to_closed","identical","risk_reduced_no_link","risk_reduced_link")}
    domain=baseline.interval(a,b)
    for x,y in zip(a,b,strict=True):
        assert x["i"]==y["i"]
        z,v=x["local"],y["local"]
        same=x["features"]["body"]==y["features"]["body"]
        if same:
            assert x["code"]==y["code"] and x["cause"]==y["cause"]
        for key,on in (
            ("math_to_step",v["M"] and z["step"]),("step_to_math",v["step"] and z["M"]),
            ("math_to_other",v["M"] and not z["M"] and not z["step"]),
            ("other_to_math",z["M"] and not v["M"] and not v["step"]),
            ("new_link",z["grounded"] and not v["grounded"]),("lost_link",v["grounded"] and not z["grounded"]),
            ("new_risk",z["assertion"] and not v["assertion"]),("removed_risk",v["assertion"] and not z["assertion"]),
            ("risk_reduced_no_link",v["assertion"] and not z["assertion"] and not z["grounded"]),
            ("risk_reduced_link",v["assertion"] and not z["assertion"] and z["grounded"]),
            ("closed_to_open",x["features"]["open"] and y["features"]["end"]),
            ("open_to_closed",x["features"]["end"] and y["features"]["open"]),
            ("identical",same)):
            if on:
                changes[key].append(x["i"])
    r={k:len(v) for k,v in changes.items()}
    assert r["math_to_step"]+r["math_to_other"]==domain["M"]["removed"]
    assert r["step_to_math"]+r["other_to_math"]==domain["M"]["added"]
    assert r["new_link"]-r["lost_link"]==domain["grounded"]["delta"]
    assert r["new_risk"]-r["removed_risk"]==domain["assertion"]["delta"]
    assert r["risk_reduced_no_link"]+r["risk_reduced_link"]==r["removed_risk"]
    return dict(counts=r,indices=changes,metrics=domain)


def consistency(fresh,prior):
    # Do not replace or pool the earlier labels.
    out={}
    assert len(fresh)==len(prior)==140
    for k in ("M","step","H","B","K","O","assertion","grounded","D","strict_step"):
        pairs=[(x,y) for x,y in zip(fresh,prior,strict=True) if k not in baseline.ref.LOCAL_TEXT or not x["image"]]
        assert all(x["id"]==y["id"] and x["i"]==y["i"] for x,y in pairs)
        both=sum(x["local"][k] and y["local"][k] for x,y in pairs)
        new=[x["i"] for x,y in pairs if x["local"][k] and not y["local"][k]]
        lost=[x["i"] for x,y in pairs if y["local"][k] and not x["local"][k]]
        out[k]=dict(n=len(pairs),before=both+len(lost),now=both+len(new),
                    agree=len(pairs)-len(new)-len(lost),both=both,new=new,lost=lost)
    return out


def describe(data,take,pairs):
    by={k:[item for item in people if item["i"] in take] for k,people in data.items()}
    assert all(len(v)==len(take) for v in by.values())
    return dict(n=len(take),results={k:report(v) for k,v in by.items()},
                pairs={a+"_"+b:flow(by[a],by[b]) for a,b in pairs})


def run(tag,blind,trial):
    assert re.fullmatch("review[0-9]{2}",tag)
    assert re.fullmatch("blind[0-9]{2}",blind) and re.fullmatch("fastblind[0-9]{2}",trial)
    verify_plan()
    out=R/tag
    out.mkdir()
    boundary=read(BOUND/"verified.json")
    assert boundary["rule"]==sha(readout.EXTRA) and boundary["rows"]==sha(BOUND/"overlap.jsonl")
    assert boundary["dev"]==sha(DEV) and boundary["train"]==sha(FIT)
    assert boundary["exposure"]==sha(G/"targets/exposure.json")
    dev,ref=collect(R/blind)
    old=baseline.retrieval()
    agreement={k:consistency(dev[k+"b"],v) for k,v in old.items()}
    strict={x["i"] for x in rows(BOUND/"overlap.jsonl") if x["strict"]}
    assert len(strict)==72
    d1=describe(dev,set(range(1,141)),DEV_PAIRS)
    d2=describe(dev,strict,DEV_PAIRS)
    assert all(x["text"]==47 for x in d2["results"].values())
    first=read(R/blind/"verified.json")
    assert all(first["paired"][k]==v["metrics"] for k,v in d1["pairs"].items())
    s,ref2=collect(R/trial)
    src=IDS/"eligibility.jsonl"
    assert sha(src)==read(IDS/"verified.json")["files"][src.name]
    audit=rows(src)
    assert all(x["id"]==y["id"] for x,y in zip(audit,s["public"],strict=True))
    masks={"all":set(range(1,129)),"primary":{x["i"] for x in audit if x["triggered"] and x["cross"]},
           "different_templates":{x["i"] for x in audit if x["triggered"] and x["unshared"]}}
    assert [len(v) for v in masks.values()]==[128,74,70]
    stats={k:describe(s,v,TRIAL_PAIRS) for k,v in masks.items()}
    assert all(not any(s[k][i]["features"]["body"]!=s["public"][i]["features"]["body"]
                       for i,v in enumerate(audit) if not v["triggered"]) for k in fast.ORDER)
    second=read(R/trial/"verified.json")
    assert second["experience"]==readout.fast_gate(s)
    for key,case in (("all",d1),("isolated",d2),("agreement",agreement),("transfer",stats)):
        dump(out/(key+".json"),case)
    lines(out/"dev_refs.jsonl",ref)
    lines(out/"trial_refs.jsonl",ref2)
    dump(out/"verified.json",dict(bench=sha(R/blind/"verified.json"),fast=sha(R/trial/"verified.json"),
         historical=sha(baseline.DEST/"verified.json"),boundary=sha(BOUND/"verified.json"),eligible=sha(src),
         rules=sha(readout.EXTRA),targets=sha(readout.RULE),experience=sha(fast.POLICY),
         people=dict(dev=140,isolated=72,trial=128,triggered_independent_ids=74,distinct_templates=70),
         source=sha(__file__),seed=42,resamples=20000,api=0,
         files={p.name:sha(p) for p in sorted(out.iterdir())}))
    print({k:(z["causes"],z["counts"]["step"]) for k,z in d1["results"].items()})


if __name__=="__main__":
    run(*sys.argv[1:])
