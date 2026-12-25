"""Join previously frozen replies to the complete success-only prompt and its visible card."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import re
import sys
from . import R, O, P, SRC, sha, qid, read, rows, lines, dump, hidden
from . import card_pairs as pairs
from .opportunity import lookup, marked, evidence
from .panel import get_plan
from .time_claims import REF, row

PINS = {
    O/"grounded42_20261220_r1/longv01":"79e81c9ea23582a3c7bffd20999fde6192c606fdbf295b4ec9373119264384b8",
    R/"sourcecheck01":"13a7f1931e68ea18825c26b4d058fe0b5df3085f81c72cb737b83301dffb913b",
    R/"mining03":"6d2ebd4778c99af1fb58be59f61b11334f8e24a7acbf064af0386536b0ffcb07",
    R/"localexp01":"e4856d73d55ab9067cdef18a8ed7252e3c4d0951aa8109ac4d67a8ffc89380e3",
    R/"expstep01":"bb015e61aac3167a84dc43652be48d825ebbbfc55cdf3f8f6077960048701cab"
}
LOCK = "69ea886dceb6b4a931a3987f1ba657b08568db66965f9ecc5083c29ac96b6cc6"
ARMS = ("public","generic","lesson")
PREFIX = "请按给定学情和指定策略写给学生。历史事实只以学情记录为准。"
START = "可用于回顾成功经验的题号仅有"
ASK = "。从中选与本题最相关的一题，准确说出两题共同的数学关系，不能推测学生用过哪种解法。"
SKIP = "没有可核实的异题成功记录。直接结合当前题引导，禁止称赞以前的表现或回忆旧题。"
END = "保留清楚的数学解释和分步提示，最后让学生自己完成下一步，不直接给出答案。"


def permitted(s):
    assert s.count(PREFIX)==1
    tail = s.split(PREFIX)[-1]
    if tail==SKIP+END:
        return []
    ids = REF.findall(tail)
    assert len(ids)==len(set(ids)) and 1<=len(ids)<=2
    assert tail==START+"、".join(f"[{v}]" for v in ids)+ASK+END
    return ids


def age(x):
    value = (datetime.fromisoformat(x["current"])-datetime.fromisoformat(x["time"])).total_seconds()
    assert value>0
    return int(value)


def available(entries, allowed=None):
    # Dev has no literal list. Its right/wrong counts are event-based (even for repeated question IDs).
    rights = [z for z in entries if z["ok"]]
    result = evidence(entries)
    result["some_right"] = bool(rights)
    result["recent_right"] = any(z["seconds"]<86400 for z in rights)
    result["recent_direct_right"] = any(z["label"]=="2" and z["seconds"]<86400 for z in rights)
    if allowed is None:
        return result
    assert len({z["old"] for z in entries})==len(entries)
    assert set(allowed)<={z["old"] for z in rights}
    options = [z for z in rights if z["old"] in allowed]
    direct = [z for z in options if z["label"]=="2"]
    result.update(required=bool(allowed),fit=bool(direct),
        other_right=any(z["old"] not in allowed for z in rights),
        lost=result["right"] and not direct,
        recent=any(z["seconds"]<86400 for z in options),
        recent_fit=any(z["seconds"]<86400 for z in direct),
        unclear=bool(options) and not direct and any(z["label"]=="?" for z in options),
        partial_only=bool(options) and not direct and any(z["label"]=="1" for z in options),
        unrelated=bool(options) and all(z["label"]=="0" for z in options))
    return result


def named(reply, current, entries, allowed, flags, times):
    tab = {z["old"]:z for z in entries}
    assert len(tab)==len(entries) and current not in tab
    refs = list(dict.fromkeys(v for v in REF.findall(reply) if v!=current))
    hit = [tab[v] for v in refs if v in tab]
    options = [tab[v] for v in allowed]
    assert all(z["ok"] for z in options)
    direct = [z["old"] for z in options if z["label"]=="2"]
    stale = [m["qid"][0] for m in times if m["flag"]]
    for m in times:
        if not m["unresolved"]:
            assert len(m["qid"])==1 and tab[m["qid"][0]]["seconds"]==m["seconds"]
            assert m["flag"]==(m["seconds"]>=86400)
    assert flags["stale"]==bool(stale)
    return dict(refs=refs, any_ref=bool(refs), on_card=bool(hit), outside=any(v not in tab for v in refs),
        in_list=any(v in allowed for v in refs), wrong=any(not x["ok"] for x in hit),
        named_direct=any(x["label"]=="2" for x in hit),
        named_fit=any(v in direct for v in refs), another=bool(direct) and not any(v in direct for v in refs),
        stale_on_list=any(v in allowed for v in stale),
        stale_no_recent=bool(stale and allowed) and not any(z["seconds"]<86400 for z in options),
        stale_no_recent_fit=bool(stale and direct) and
            not any(z["seconds"]<86400 and z["label"]=="2" for z in options),
        **{k:flags[k] for k in ("guided_end","transfer_end","flip","process","unsupported","stale",
                                "error","progress","target","exact_time")})


def safe_rows(p,h):
    assert sha(p)==h
    return rows(p)


def total(group, field):
    return {k:sum(x[field][k] for x in group) for k,v in group[0][field].items()
            if isinstance(v,bool)} if group else {}


def summary(group, fit=True):
    return dict(n=len(group),q=len({x["q"] for x in group}),events=sum(len(x["entries"]) for x in group),
                card=total(group,"availability"),arms={k:total(group,k) for k in ARMS} if fit else {})


def prior(table, checked, people):
    prev = {}
    visible = {(x["i"],z["old"],z["time"],z["ok"]) for x in people for z in x["entries"]}
    for z in checked:
        if not z["oncard"]:
            continue
        k = z["q"]+"|"+z["old"]
        assert k in table
        assert (z["i"],z["old"],z["time"],z["correct"]) in visible
        assert prev.setdefault(k,z["mark"])==z["mark"]
    matrix = Counter(v+table[k]["label"] for k,v in prev.items())
    diffs = [{"pair":k,"before":v,**table[k]} for k,v in prev.items() if v!=table[k]["label"]]
    binary = [v for v in diffs if "2" in (v["before"],v["label"])]
    return dict(common=len(prev),same=len(prev)-len(diffs),binary_agree=len(prev)-len(binary),
                grid=dict(sorted(matrix.items())),changed=diffs)


def messages(sample, request, prompts, i):
    assert sample["id"]==request["id"] and request["i"]==i
    assert sample["public"]==prompts["public"][i]["public"]
    assert sample["teacher"][0]==sample["public"][0]
    teacher = sample["teacher"][1]["content"]
    assert teacher.startswith(sample["public"][1]["content"]+"\n")
    for a in ARMS:
        x=prompts[a][i]
        assert x["id"]==sample["id"] and x["prediction"]==sample["prediction"]
        if a=="public":
            continue
        suffix = request["control" if a=="generic" else a]
        assert x["public"]==[sample["teacher"][0],dict(role="user",content=teacher+"\n备课时再检查一步\n"+suffix)]
    return permitted(teacher)


def get_idx(folder):
    assert sha(folder/"lock.json")==LOCK
    seal=read(folder/"lock.json")
    assert seal["setup"]==sha(folder/"setup.json")
    assert seal["labels"]=={p.name:sha(p) for p in (folder/"notes").glob("*.jsonl")}
    n=pairs.check(folder)["terms"]
    keys=read(folder/"keys.json")
    notes=marked(folder)
    assert len(keys)==len(set(keys))==n
    assert [z["n"] for z in notes]==list(range(1,n+1))
    return dict(zip(keys,notes,strict=True))


def fit_rows(folder, idx, pins, fit):
    job=R/pins["expstep01"]["job"]
    assert pins["expstep01"]["inputs"]==sha(job/"verified.json")
    assert read(job/"verified.json")["source"]=="mining03"
    v=pins["localexp01"]
    assert v["lock"]==pins["expstep01"]["lock"]==sha(R/v["source"]/"lock.json")
    assert sha(R/"localexp01/verified.json")==pins["expstep01"]["results"]
    outcomes=safe_rows(R/"expstep01/people.jsonl",pins["expstep01"]["people"])
    prompts={a:safe_rows(R/"mining03"/(a+".jsonl"),pins["mining03"]["outputs"][a+".jsonl"])
             for a in (*ARMS,"routing")}
    answers={a:safe_rows(R/"localexp01"/(a+".jsonl"),v["records"][a]) for a in ARMS}
    assert all(len(v)==128 for v in [*prompts.values(),*answers.values()])
    res=[]
    for i,(x,s,p,r) in enumerate(zip(rows(folder/"choices.jsonl"),fit,outcomes,prompts["routing"],strict=True)):
        assert (x["q"],x["image"])==(p["q"],p["image"])==(r["q"],r["image"])
        assert i==p["i"]==x["i"]-1 and qid(s)==x["q"]
        allowed=messages(s,r,prompts,i)
        entries=[dict(lookup(y,idx),seconds=age(dict(y,current=x["current"]))) for y in x["entries"]]
        item=dict(x,entries=entries,allowed=allowed,availability=available(entries,allowed))
        for a in ARMS:
            z=answers[a][i]
            assert z["i"]==i and z["id"]==s["id"] and z["qid"]==x["q"] and z["code"]==p[a]["code"]
            matches=row(s,i,z["reply"],a)["matches"]
            assert matches==p["times"][a]
            item[a]=named(z["reply"],x["q"],entries,allowed,p[a],matches)
        res.append(item)
    assert Counter(len(x["allowed"]) for x in res)=={0:1,1:71,2:56}
    return res


def run(dest,folder):
    dest.mkdir()
    idx=get_idx(folder)
    assert all(sha(f/"verified.json")==h for f,h in PINS.items())
    v={f.name:read(f/"verified.json") for f in PINS}
    plan=get_plan()
    fit,dev=rows(P/"fit.jsonl"),rows(P/"dev.jsonl")
    for pool,name in ((fit,"fit"),(dev,"dev")):
        assert [z["id"] for z in pool]==plan[name]
    assert not plan["sealed"] and set(plan["fit"]).isdisjoint(plan["dev"])
    people=fit_rows(folder,idx,v,fit)
    old=safe_rows(O/"grounded42_20261220_r1/longv01/inspected.jsonl",v["longv01"]["inspected"])
    agreement=prior(idx,old,people)
    development=[]
    for i,(x,s) in enumerate(zip(safe_rows(R/"sourcecheck01/inspected.jsonl",v["sourcecheck01"]["data"]),dev,strict=True),1):
        assert x["i"]==i and x["q"]==qid(s)
        entries=[dict(z,seconds=age(dict(z,current=x["current"]))) for z in x["entries"]]
        a=available(entries)
        assert all(a[k]==vv for k,vv in x["availability"].items())
        development.append(dict(i=i,q=x["q"],entries=entries,image=x["image"],availability=a))
    assert {x["q"] for x in people}.isdisjoint(x["q"] for x in development)
    groups={}
    for pool,key in ((people,"fit"),(development,"dev")):
        cuts=dict(all=pool,text=[x for x in pool if not x["image"]],image=[x for x in pool if x["image"]])
        if key=="fit":
            cuts.update({k:[x for x in pool if x["availability"][k]]
                         for k in ("fit","required","recent_fit","only_wrong","unrelated","unclear","partial_only")})
            cuts.update(no_option=[x for x in pool if not x["allowed"]],
                        no_direct=[x for x in pool if not x["availability"]["any_direct"]],
                        required_without_fit=[x for x in pool if x["allowed"] and not x["availability"]["fit"]],
                        required_without_recent=[x for x in pool if x["allowed"] and not x["availability"]["recent"]],
                        older_fit=[x for x in cuts["fit"] if not x["availability"]["recent_fit"]])
        groups[key]={k:summary(z,key=="fit") for k,z in cuts.items()}
        lines(dest/(key+".jsonl"),pool)
    g=groups["fit"]
    assert g["all"]["events"]==309 and groups["dev"]["all"]["events"]==362
    assert g["fit"]["n"]+g["required_without_fit"]["n"]==g["required"]["n"]==127
    for a,b in g["all"]["arms"].items():
        assert all(b[k]==val for k,val in v["expstep01"]["stats"]["all"]["conditions"][a].items() if k in b)
    dump(dest/"verified.json",dict(inputs={str(p.relative_to(O)):h for p,h in PINS.items()},lock=LOCK,
        folder=folder.name,program={p.name:sha(p) for p in [Path(__file__),SRC/"time_claims.py",SRC/"card_pairs.py"]},
        files={f.name:sha(f) for f in dest.glob("*.jsonl")},groups=groups,previous=agreement,
        steps=0,api=0,fit=0,forward=0,dev_outputs=0,paired=len(idx)))
    print(g["all"]["card"],agreement["common"],agreement["binary_agree"])


if __name__=="__main__":
    hidden()
    output,input_dir=sys.argv[1:]
    assert re.fullmatch(r"permitted\d+",output) and re.fullmatch(r"allcards\d+",input_dir)
    run(R/output,R/input_dir)
