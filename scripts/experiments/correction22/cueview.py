"""Offline exhibit for the two distinct forks. A preview can show real drafts without forward scores."""
from pathlib import Path
import sys, json, re, math, statistics
from . import R,SRC,sha,read,rows,dump,hidden,header
from . import cue
from .edit import decode
from .replay_math import anchor


def word(i):
    v=decode([i])
    if "\ufffd" in v:return "字节片段 #"+str(i)
    if not v.strip():return repr(v)[1:-1].replace(" ","␣")
    return v


def scalar(side,z):
    assert z["new"]>0 and z["old"]>0 and math.isclose(z["margin"],math.log(z["new"]/z["old"]),abs_tol=1e-8)
    r={k:z[k] for k in ("new","old","top","margin")}
    r["best"]=word(z["top"])
    for k in ("avg","total","direction"):
        if k in z:r[k]=z[k]
    if "avg" in z:
        assert math.isclose(z["avg"],z["new_path"]["avg"]-z["old_path"]["avg"],abs_tol=1e-12)
        r["old_lp"]=z["old_path"]["lp"]
        r["new_lp"]=z["new_path"]["lp"]
        assert len(r["old_lp"])==side["n_old"] and len(r["new_lp"])==side["n_new"]
    return r


def extract(plan,addition=None):
    table,work=anchor("live01")
    samples,labels=cue.frozen(plan)
    live=R/"kl_fit02"
    trained=rows(live/"result/rollouts.jsonl")
    original=rows(live/"payload/fit.jsonl")
    assert sha(live/"payload/fit.jsonl")==read(live/"payload/bind.json")["sha"]["fit.jsonl"]
    assert sha(live/"result/rollouts.jsonl")==read(live/"returned.json")["files"]["result/rollouts.jsonl"]
    by={};raw={};pins={};cases=[];skips=[]
    if addition:
        assert re.fullmatch(r"cue_fit[5-9]\d",addition)
        field=R/addition
        v=read(field/"verified.json")
        assert sha(field/"verified.json")==read(field/"review.json")["summary"]
        assert v["plan"]==sha(R/plan/"verified.json") and not v["technical"]
        assert v["anchors"]==128 and v["pairs"]==22 and v["api"]==v["steps"]==0
        assert v["rows"]==sha(field/"measured.jsonl")
        by={x["i"]:x for x in rows(field/"measured.jsonl")}
        d=R/v["source"]
        assert sha(d/"verified.json")==v["reference"]
        assert sha(d/"measured.jsonl")==read(d/"verified.json")["row"]
        raw={(x["i"],x["which"]):x for x in rows(d/"measured.jsonl")}
        assert len(raw)==44 and len(by)==22
        pins={addition:sha(field/"verified.json"),v["source"]:v["reference"]}
    for i,(t,w,x,a,u,l) in enumerate(zip(table,work,original,trained,samples,labels,strict=True)):
        assert t["id"]==w["id"]==x["id"]==a["id"]==u["id"]==l["id"]
        assert t["i"]==w["i"]==x["i"]==a["i"]==u["i"]==l["i"]==i
        if not l["eligible"]:
            if t["math"]:skips.append(dict(i=i+1,q=l["q"],why=l["reason"]))
            continue
        z=l["local"]
        b=t["data"]["splice"]
        d=live/"live"/f"{i//4+1:02d}"
        task=read(d/"tasks.json")[i%4]
        rev=read(d/"reviews.json")[i%4]
        assert rev["key"]==t["key"] and task["id"]==a["id"] and task["draft"]["tokens"]==a["tokens"]
        edit=rev["outcome"]["edit"]
        assert edit["why"]==l["notes"]["review"] and edit["k"]==b["k"]
        assert (edit["a"],edit["b"])==(b["new"],b["old"])
        text=task["draft"]["content"]
        lo,hi=z["chars"]
        assert text[lo:hi]==z["raw"] and text.startswith(z["retained"])
        k=z["k"]
        assert a["tokens"][:k]==u["prefix"] and decode(u["prefix"])==z["retained"]
        assert text[len(z["retained"]):].startswith(z["before"])
        assert z["retained"]==text[:lo]+z["raw"][:len(z["retained"])-lo] if len(z["retained"])>=lo else text.startswith(z["retained"])
        assert t["approved"]==a["accepted"] and a["step"]==i//4+1
        info=dict(i=i+1,q=t["q"],step=a["step"],approved=t["approved"],defined=l["prompt_len"],
            stem=header(x).split("知识点:")[0].strip().split("]",1)[1].strip().replace("$$",""),
            image=t["image"],quote=t["quote"],proposal=edit["text"],context=z["retained"][-58:],
            left=text[:lo],right=text[hi:],wrong=z["raw"],righted=z["contrast"],note=t["note"],
            teacher=l["notes"],actual=t["count"],literal=z["literal"],represented=z["covered"],
            used=z["trained_with_reason"],tokens=[l["n_old"],l["n_new"]],matches=t["same"],
            first=dict(k=b["k"],old=word(b["old"]),new=word(b["new"]),used=b["trained_with_reason"]),
            local=dict(k=k,old=word(z["old"]),new=word(z["new"]),oldId=z["old"],newId=z["new"]),
            position=[len(a["prompt"])+k-1,l["prompt_len"]+k-1],
            oldTokens=[word(v) for v in u["choices"][1-l["winner"]]],
            newTokens=[word(v) for v in u["choices"][l["winner"]]],measure=None)
        if by:
            loc=raw[i,"local"]
            s=loc["score"]
            actual=by[i]
            assert (actual["q"],actual["k"],actual["old"],actual["new"])==(l["q"],k,z["old"],z["new"])
            assert actual["base"]==s["base"]
            assert ("active" in s)==info["represented"] and not info["used"]
            info["measure"]={name:scalar(l,rec) for name,rec in actual["scores"].items()}
            info["student"]={name:scalar(l,s[name]) for name in ("base","ce","mix","kl")}
            info["original"]=scalar(l,s["active"]) if "active" in s else None
        cases.append(info)
    assert len(cases)==22 and len(skips)==6 and sum(x["used"] for x in cases)==0
    assert sum(x["represented"] for x in cases)==19 and sum(x["literal"] for x in cases)==19
    diff=[x["local"]["k"]-x["first"]["k"] for x in cases]
    assert min(diff)==0 and diff.count(0)==2 and statistics.median(diff)==11
    assert [x["i"] for x in cases if x["matches"]]==[19]
    assert [x["i"] for x,n in zip(cases,diff,strict=True) if n==0]==[19,47]
    return dict(cases=cases,skip=skips,preview=not addition),pins


def run(dest,plan,addition=None):
    assert not dest.exists()
    dest.mkdir(parents=True)
    data,pins=extract(plan,addition)
    js=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    template=SRC/"cueview.html"
    doc=template.read_text("utf8")
    assert doc.count("@@DATA@@")==1
    out=dest/"只给关系.html"
    out.write_text(doc.replace("@@DATA@@",js),encoding="utf8")
    dump(dest/"verified.json",dict(plan=plan,manifest=sha(R/plan/"verified.json"),pins=pins,preview=not addition,
        template=sha(template),code=sha(Path(__file__)),html=sha(out),scored=22 if addition else 0,
        people=128,not_scored=6,fit=0,forward=0,api=0,steps=0))
    print(dest,sha(out))


if __name__=="__main__":
    op,tag,plan,*rest=sys.argv[1:]
    assert tag.isalnum() and re.fullmatch(r"cueplan\d+",plan)
    if op=="preview":
        assert not rest
        run(Path(".codex_tmp")/("correction22_"+tag),plan)
    else:
        hidden()
        assert op=="build" and len(rest)==1
        run(R/tag,plan,rest[0])
