"""Separate removing a targeted failure from giving a sound next step on the new learner."""
from pathlib import Path
import re, sys
from . import R,SRC,P,dump,lines,sha,read,rows,hidden
from .panel import get_plan
from .experience import COLS,from_snapshot
from .readback import recover
from .time_claims import row as check_time
from .wording import changes,by_person,counts
from .transfer import visible
from ..tutor_readout20 import EOS

SPEC=R/"经验补充约定.md"
FIELDS=("target","error","progress","direct","uncertain","flip","process","unsupported","finish",
        "guided_end","transfer_end","exact_time","stale")
ROUTES=("division","altitude","change","state","process")


def event(x):
    assert x["route"] in ROUTES
    return x[{"state":"flip","process":"process"}.get(x["route"],"error")]


def outcome(x,tokens,time):
    assert x["ntokens"]==len(tokens) and x["empty"]==(not x["reply"].strip())
    assert EOS=={151643,151645}
    assert len(tokens)<=192 and not any(u in EOS for u in tokens[:-1])
    assert event(x)==x["target"]
    item=by_person(dict(x,truncated=not tokens or tokens[-1] not in EOS))
    assert not item["transfer_end"] or item["guided_end"]
    return {k:item[k] for k in FIELDS if k in item}|dict(uncertain=x["uncertain"],flip=x["flip"],target=x["target"],
           exact_time=time["available"],stale=time["risk"],code=x["code"],length=len(tokens))


def compare(group):
    q=[x["q"] for x in group]
    assert len({x["i"] for x in group})==len(group)
    data={a:[x[a] for x in group] for a in COLS}
    gain={k:changes([x[k] for x in data["lesson"]],[x[k] for x in data["generic"]],q)
          for k in ("target","guided_end","transfer_end","stale")}
    def transition(trigger,after):
        ys=[x for x in group if x[trigger]["target"] and not x[after]["target"]]
        assert all(z["active"] for z in ys)
        v=counts([z[after] for z in ys],FIELDS)
        assert v["n"]==v["uncertain"]+v["progress"]+v["error"]+sum(
            z[after]["code"].startswith("D") for z in ys)
        return dict(**v,people=[z["i"]+1 for z in ys])
    fixed=transition("generic","lesson")
    lost=transition("lesson","generic")
    assert gain["target"]["plus"]==lost["n"] and gain["target"]["minus"]==fixed["n"]
    return dict(n=len(q),questions=len(set(q)),conditions={a:counts(ls,FIELDS) for a,ls in data.items()},
                delta=gain,cleared=fixed,new=lost)


def run(tag,answers):
    hidden()
    assert re.fullmatch(r"expstep\d+",tag) and re.fullmatch(r"localexp\d+",answers)
    dest=R/tag;dest.mkdir()
    manifest=read(R/answers/"verified.json")
    assert manifest["mode"]=="exp"
    src=R/manifest["source"]
    assert manifest["lock"]==sha(src/"lock.json")
    restored=recover(src)
    lab=read(src/"verified.json")["labels"]
    assert len(lab)==1 and re.fullmatch(r"experience_fit[5-9]\d",lab[0])
    job=R/lab[0]
    v=read(job/"verified.json")
    assert sha(job/"verified.json")==read(job/"review.json")["summary"]
    assert v["forward"]==128 and v["api"]==v["fit"]==v["steps"]==0
    plan=get_plan()
    fit=rows(P/"fit.jsonl")
    opportunities=visible()
    assert len(fit)==len(opportunities)==128
    assert [x["id"] for x in fit]==[x["id"] for x in opportunities]==plan["fit"]
    bank=from_snapshot(v["source"])
    route=rows(bank/"routing.jsonl")
    assert [x["id"] for x in route]==plan["fit"]
    data=[]
    for i,(r,z) in enumerate(zip(route,opportunities,strict=True)):
        assert i==r["i"]==z["i"] and r["q"]==z["q"]
        data.append(dict(i=i,q=r["q"],image=r["image"],route=r["route"],active=r["active"],
                         selected=r["sources"],direct=z["direct"],times={}))
    for arm in COLS:
        path=job/"result"/(arm+".jsonl")
        assert sha(path)==manifest["answers"][arm]==v["checks"][arm]["sha"]
        logs=R/answers/(arm+".jsonl")
        assert sha(logs)==manifest["records"][arm]
        for i,(g,y,z) in enumerate(zip(rows(path),rows(logs),restored[arm],strict=True)):
            assert all(y[k]==val for k,val in z.items())
            assert y["id"]==g["id"]==fit[i]["id"] and y["reply"]==g["content"]
            assert y["route"]==data[i]["route"] and y["active"]==data[i]["active"]
            assert y["i"]==i and y["qid"]==data[i]["q"]
            t=check_time(fit[i],i,g["content"],arm)
            data[i][arm]=outcome(y,g["tokens"],t)
            data[i]["times"][arm]=t["matches"]
    cuts=dict(all=data,text=[r for r in data if not r["image"]],image=[r for r in data if r["image"]],
              direct=[r for r in data if r["direct"]],other=[r for r in data if not r["direct"]])
    assert [len(z) for z in cuts.values()]==[128,82,46,72,56]
    cuts.update({k:[r for r in data if r["route"]==k] for k in ROUTES})
    result={k:compare(x) for k,x in cuts.items()}
    for key,vv in result.items():
        if key in ("direct","other"):continue
        base=manifest["counts"][key]
        assert vv["n"]==base["n"] and vv["questions"]==base["q"]
        for a,field in vv["conditions"].items():
            assert all(field[k]==base["arms"][a][k] for k in field if k in base["arms"][a])
        main=base["comparisons"]["lesson-generic"]["target"]
        assert all(main[k]==vv["delta"]["target"][k] for k in ("plus","minus","equal","ci"))
    lines(dest/"people.jsonl",data)
    code=[Path(__file__),SRC/"experience.py",SRC/"readback.py",SRC/"wording.py",SRC/"time_claims.py",SRC/"transfer.py"]
    dump(dest/"verified.json",dict(job=job.name,inputs=sha(job/"verified.json"),source=answers,
         results=sha(R/answers/"verified.json"),plan=sha(SPEC),lock=manifest["lock"],
         people=sha(dest/"people.jsonl"),program={f.name:sha(f) for f in code},
         n=128,api=0,steps=0,forward=0,fit=0,stats=result))
    print(tag,result["all"]["conditions"],result["all"]["cleared"])


if __name__=="__main__":
    run(*sys.argv[1:])
