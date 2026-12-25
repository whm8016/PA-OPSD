"""Pair the exact edits used by each treatment with later fixed-public-prefix measurements."""
from collections import Counter
from pathlib import Path
import re,sys,statistics
from . import R,BASE,ARMS,sha,read,rows,lines,dump,hidden
from .panel import get_plan

RULE=R/"逐处回看约定.md"


def cut_direction(group,raw,gap=0.):
    if group=="ce":
        assert raw["ce"]>0
        return "new"
    if group=="kl":
        if raw["reverse_kl"]:return "old"
        return "new" if raw["kl"]>max(1e-5,gap) else "unclear"
    assert group=="mix" and sum(int(raw[k]) for k in ("reverse_mix","positive_mix","uncertain_mix"))==1
    if raw["reverse_mix"]:return "old"
    return "new" if raw["positive_mix"] else "unclear"


def decisions(files):
    plan=get_plan()
    root=R/"influence01"
    v=read(root/"verified.json")
    assert v["events"]==sha(root/"edits.jsonl") and not v["technical"]
    edits={(r["branch"],r["i"]):r for r in rows(root/"edits.jsonl")}
    assert len(edits)==48
    files.extend([R/"plan.json",root/"verified.json",root/"edits.jsonl",RULE,Path(__file__)])
    ans=[]
    for branch in ("mix","ce","kl"):
        job=R/(branch+"_fit02")
        report=read(job/"verified.json")
        assert report["fit"]==128 and report["unmodified_teacher"]==BASE and report["key"]==branch
        comp=R/"pairedfit01"
        cut=comp/(branch+"_fit.jsonl")
        assert v["inputs"][branch]==sha(cut) and v["bindings"]["pairedfit01"]==sha(comp/"verified.json")
        assert sha(job/"verified.json")==read(comp/"verified.json")["input"][branch]
        src=job/"result/rollouts.jsonl"
        assert sha(src)==read(job/"returned.json")["files"]["result/rollouts.jsonl"]
        files.extend([src,job/"returned.json",job/"verified.json",cut,comp/"verified.json"])
        for i,(x,z) in enumerate(zip(rows(cut),rows(src),strict=True)):
            assert x["i"]==i==z["i"] and x["id"]==z["id"]==plan["fit"][i]
            assert z["accepted"]==x["accepted"]==((branch,i) in edits)
            if not x["accepted"]:continue
            e=edits.pop((branch,i))
            k=x["cut"]
            assert e["k"]==z["k"]==k and e["q"]==x["q"]
            assert e["kind"]==x["kind"] and e["in_quote"]==x["changed_in_quote"]
            assert z["tokens"][:k]==z["gold"][:k] and z["tokens"][k]==x["old"]==e["b"]
            assert z["gold"][k]==x["new"]==e["a"]!=e["b"]
            assert z["student_index"]==len(z["prompt"])+k-1
            assert z["teacher_index"]==len(z["teacher"])+k-1
            assert x["ce"]==(len(z["gold"])-k if branch!="kl" else 0)
            assert x["kl"]==(1 if branch!="ce" else 0)
            assert abs(x["student"]-(z["student"][0]-z["student"][1]))<1e-6
            assert abs(x["margin"]-(z["teacher_feedback"][0]-z["teacher_feedback"][1]))<1e-6
            assert all(x[f+"_piece"]==e[f] for f in ("old","new"))
            a,b=x["quote_tokens"]
            assert e["in_quote"]==(a<=k<b)
            ans.append(dict(arm=branch,i=i,q=x["q"],step=z["step"],k=k,a=e["a"],b=e["b"],kind=x["kind"],
                  quote=x["quote"],span=x["quote_tokens"],inside=e["in_quote"],old=e["old"],new=e["new"],
                  ce=x["ce"],kl=x["kl"],teacher=x["margin"],gain=x["teacher_gain"],at_step=x["student"],
                  toward=cut_direction(branch,e,x["observer_gap"]),link=f'view01/逐题纠错.html#{branch}-{i+1}'))
        assert sum(1 for r in ans if r["arm"]==branch)==report["accepted"]
    assert not edits and sum(r["kind"]=="数学" for r in ans)==10
    return ans


def match(row,rec):
    assert row["arm"] in rec["sources"]
    assert all(row[y]==rec[y] for y in ("i","k","a","b"))
    before=rec["margins"]["base"]
    after=rec["margins"][row["arm"]]
    return dict(**row,base=before,after=after,change=after-before,
                during=after-row["at_step"],fixed=before<=0<after,lost=after<=0<before,
                first_gap=abs(row["at_step"]-before) if row["step"]==1 else None)


def summarize(items):
    assert items
    n=len(items)
    out=dict(n=n,math=sum(d["kind"]=="数学" for d in items),inside=sum(x["inside"] for x in items),
          teacher_new=sum(x["teacher"]>1e-5 for x in items),teacher_old=sum(x["teacher"]< -1e-5 for x in items),
          direct=dict(Counter(x["toward"] for x in items)),ce=sum(x["ce"] for x in items),kl=sum(x["kl"] for x in items))
    if "after" in items[0]:
        out.update(base_preferred=sum(x["base"]>0 for x in items),end_preferred=sum(x["after"]>0 for x in items),
            fixed=sum(x["fixed"] for x in items),lost=sum(x["lost"] for x in items),mean=statistics.mean(x["change"] for x in items),
            change=dict(Counter("up" if x["change"]>0 else "down" if x["change"]<0 else "tie" for x in items)),
            paired=dict(Counter(x["toward"]+("_up" if x["change"]>0 else "_down" if x["change"]<0 else "_tie") for x in items)),
            gap=max((x["first_gap"] for x in items if x["first_gap"] is not None),default=None))
        assert out["end_preferred"]==out["base_preferred"]+out["fixed"]-out["lost"]
    return out


def after_all(data,tag,files):
    assert re.fullmatch("revisit_fit[0-9]+",tag)
    path=R/tag
    v=read(path/"verified.json")
    assert v["steps"]==0 and v["forward"]==128 and not v["technical"]
    assert v["rows"]==sha(path/"margins.jsonl") and set(v["labels"])=={a+"_fit02" for a in ARMS}
    assert v["prior_match"]==42 and v["supplementary_match"]==21
    files.extend([path/"verified.json",path/"margins.jsonl",path/"payload/bind.json"])
    records=rows(path/"margins.jsonl")
    inputs=rows(path/"payload/inputs.jsonl")
    assert sha(path/"payload/inputs.jsonl")==read(path/"payload/bind.json")["sha"]["inputs.jsonl"]
    files.append(path/"payload/inputs.jsonl")
    pairs={}
    for arm in ARMS:
        raw=rows(R/(arm+"_fit02")/"result/rollouts.jsonl")
        for rec in records:
            if arm not in rec["sources"]:continue
            i=rec["i"]
            r=raw[i]
            assert (arm,i) not in pairs
            assert r["id"]==rec["id"]==inputs[i]["id"]
            task=inputs[i]["cuts"][rec["num"]]
            assert task["pre"]==r["tokens"][:r["k"]] and task["sources"]==rec["sources"]
            pairs[arm,i]=rec
    assert len(pairs)==len(data)
    final=[match(t,pairs.pop((t["arm"],t["i"]))) for t in data]
    assert not pairs
    return final

def run(tag,*extra):
    assert re.fullmatch("cuts[0-9]+",tag) and len(extra) in (0,1)
    dest=R/tag
    dest.mkdir()
    files=[]
    data=decisions(files)
    if extra:
        first=R/"cuts01"
        pre=read(first/"verified.json")
        assert all(sha(Path(p))==h for p,h in pre["files"].items())
        assert sha(first/"cases.jsonl")==pre["cases"] and rows(first/"cases.jsonl")==data
        files.extend([first/"verified.json",first/"cases.jsonl"])
        data=after_all(data,extra[0],files)
    info={}
    for a in ("mix","ce","kl"):
        items=[r for r in data if r["arm"]==a]
        summary=summarize(items)
        if extra:
            old=read(R/extra[0]/"verified.json")["effects"][a][a]
            assert summary["n"]==old["positions"]==old["people"]
            assert abs(summary["mean"]-old["conditional"]["mean"])<1e-10
            assert summary["fixed"]==old["fixed"] and summary["lost"]==old["lost"]
            summary["ci"]=old["ci"]
        info[a]=dict(fit=128,selected=summary,math_only=summarize([r for r in items if r["kind"]=="数学"]))
    lines(dest/"cases.jsonl",data)
    dump(dest/"verified.json",dict(observations=info,actual_training_edits=len(data),files={str(p):sha(p) for p in files},
        cases=sha(dest/"cases.jsonl"),revisit=extra[0] if extra else None,steps=0,forward=0,api=0))
    print({a:g["selected"] for a,g in info.items()})


if __name__=="__main__":
    hidden()
    run(*sys.argv[1:])
