"""Generate a self-contained offline reader. All scores and labels are joined by original student key."""
import base64,sys
from collections import Counter
from .common import *
from .analysis import get_paths,FIELDS,profile
from .evidence_audit import MAP
from .transfer import history
from .coverage_link import EXPERT
from ..history_retrieval420.live import cc

TITLES={
    "v4_public":"V4 · 420 人第 1 轮","v4cycle02e2":"V4 · 420 人第 2 轮",
    "v4cycle02e3":"V4 · 420 人第 3 轮","v4cycle02e4":"V4 · 420 人第 4 轮",
    "mix01":"V4 · 第 1 轮后换稿 128 人","a_public":"旧 A · 128 人第 1 轮",
    "acycle01e2":"旧 A · 128 人第 2 轮","acycle01e3":"旧 A · 128 人第 3 轮",
    "v4_oracle":"V4 · 第 1 轮金标诊断","a_oracle":"旧 A · 第 1 轮金标诊断",
    "v4_old":"V4 · 第 1 轮上限 192","a_old":"旧 A · 第 1 轮上限 192"}

def safe(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<","\\u003c").replace("&","\\u0026")

def main(out,report,evidence,curves,focus,mathdir=None):
    stats=read(report/"summary.json")
    run=stats["runs"]
    ev=read(evidence/"verified.json")
    trace=read(curves/"verified.json")
    assert sha(curves/"loss.png")==trace["png"]
    assert set(ev["groups"])==set(run).intersection(MAP)
    assert focus in run and focus!="v4_public"
    assert set(run)<=set(TITLES)
    refs=gold()
    verify=read(R/"link01/verified.json")
    assert verify["expert"]==sha(EXPERT) and verify["dev"]==sha(R/"link01/dev.jsonl")
    coverage={x["id"]:x for x in rows(R/"link01/dev.jsonl")}
    raw={x["sample_id"]:cc.unpack(x)[1] for x in rows(B/"live_harness_20261222_r1/pool01/public.jsonl") if x["sample_id"] in coverage}
    assert len(raw)==len(coverage)==140
    dv={v:rows(dataset(v)/"dev.jsonl") for v in ("V4","A")}
    cards=[]
    for j,x in enumerate(dv["V4"]):
        q=x["public"][1]["content"].split("学情记录\n")[0].strip()
        r=refs[x["id"]]
        link=coverage[x["id"]]
        prefix=raw[x["id"]]
        assert len(prefix)==199 and link["i"]==j+1
        inputs={}
        for a in dv:
            student=dv[a][j]
            assert student["id"]==x["id"]
            assert student["public"][1]["content"].split("学情记录\n")[0].strip()==q
            h=history(student)
            ids={v.splitlines()[0].strip("[]") for v in h}
            assert all(y in prefix for y in h)
            missing=sorted(set(link["expert"])-ids)
            if a=="V4":assert missing==link["missing"]
            records=[dict(pos=k,record=v) for k,v in enumerate(prefix,1) if v.splitlines()[0].strip("[]") in missing]
            inputs[a]=dict(public=student["public"],h=h,prediction=student["prediction"],missing=missing,
                         omitted=records,found=sorted(ids&set(link["expert"])))
        cards.append(dict(i=j+1,question=q,q=q.splitlines()[1],inputs=inputs,
               ref=r["content"],label=r["diagnosis"],policy=r["strategy"],items={},refs=link["expert"]))
    assert len(cards)==140 and len({s["q"] for s in cards})==92
    tags=[tag for tag in TITLES if tag in run]
    full_math={}
    math_receipt=None
    if mathdir:
        detail=read(mathdir/"verified.json")
        assert sha(mathdir/"pairs.jsonl")==detail["raw"] and detail["history"]==sha(evidence/"verified.json")
        pairs=rows(mathdir/"pairs.jsonl")
        assert len(pairs)==140
        math_receipt=sha(mathdir/"verified.json")
        for name,side in (("v4_public","first"),("v4cycle02e4","fourth")):
            assert detail["source"][name]["answer"]==run[name]["source"]
            full_math[name]=[p[side] for p in pairs]
    models={}
    for tag in tags:
        path,ans=get_paths(tag)
        assert sha(path)==run[tag]["scores"] and sha(ans)==run[tag]["source"]
        scores=rows(path)
        marks=[];cases={}
        if tag in MAP:
            marks=rows(evidence/(tag+".jsonl"))
            assert ev["groups"][tag]["scores"]==sha(path) and len(marks)==140
            orig={"v4_public":"v4","a_public":"a"}.get(tag,tag)
            cp=R/("cases_"+orig)
            assert sha(cp/"cases.jsonl")==read(cp/"verified.json")["data"]
            cases={k["i"]:k for k in rows(cp/"cases.jsonl")}
        profile_=profile(tag)
        total=0;count=0
        for j,(card,s,y) in enumerate(zip(cards,scores,rows(ans),strict=True)):
            ini=dv[profile_][j]
            x=oracle(ini,refs[ini["id"]]) if tag.endswith("_oracle") else ini
            assert x["id"]==s["id"]==y["id"] and y["prompt"]==prompt(x["public"])
            assert x["prediction"]==y["prediction"]
            if tag.endswith("_oracle"):
                card["inputs"][profile_]["oracle"]=x["public"]
            sc=s["result"]["scores"]
            val=[sc[k] for k in FIELDS+["overall_score"]] if sc else None
            if val:
                total+=sum(val[:4])/4
                count+=1
            item=dict(result=val,ce=sum(val[:4])/4 if val else None,why=s["result"]["reason"] if val else None,
                      n=len(y["tokens"]),eos=y["tokens"][-1] in EOS,text=y["content"],pred=y["prediction"])
            if marks:
                m=marks[j]
                assert m["id"]==x["id"] and m["content"]==item["ce"] and m["i"]==card["i"]
                item.update(label=m["label"],note=m["note"])
            if j+1 in cases:
                t=cases[j+1]
                assert t["id"]==x["id"] and t["answer"]==item["text"]
                item.update(math=t["mark"],check=t["check"])
            if tag in full_math:
                t=full_math[tag][j]
                assert t["id"]==x["id"] and t["answer"]==item["text"] and t["score"]==item["ce"]
                assert t["history"]==item["label"]
                item["review"]={k:t[k] for k in ("E","U","D","note")}
            card["items"][tag]=item
        assert count==run[tag]["graded"]
        if count==140:assert abs(total/140-run[tag]["mean"][-1])<1e-6
        else:assert run[tag]["mean"]==[None]*6
        models[tag]=dict(title=TITLES[tag],arm=profile_,graded=count,mean=run[tag]["mean"],n=run[tag]["n"],length=run[tag]["length"],
                         no_eos=run[tag]["no_eos"],bad=sum(t["label"]=="E" for t in marks) if marks else None,
                         pending=sum(t["label"]=="U" for t in marks) if marks else None,math_review=tag in full_math)
    art=base64.b64encode((curves/"loss.png").read_bytes()).decode("ascii")
    source=SRC/"reader.html"
    text=source.read_text(encoding="utf8")
    assert text.count("{{PAYLOAD}}")==text.count("{{CHART}}")==1
    b=dict(tags=tags,models=models,cards=cards,focus=focus,pairs=stats["pairs"])
    text=text.replace("{{CHART}}",art).replace("{{PAYLOAD}}",safe(b))
    target=out/"index.html"
    with target.open("x",encoding="utf8") as handle:handle.write(text)
    dump(out/"verified.json",dict(keys=tags,focus=focus,n=len(cards),answers=len(tags)*len(cards),source=sha(Path(__file__)),
        template=sha(source),input=sha(report/"summary.json"),review=sha(evidence/"verified.json"),curve=trace["png"],
        output=sha(target),calls=0,offline=True,coverage=verify["dev"],math_review=math_receipt))
    print(target,len(tags),len(cards))

if __name__=="__main__":
    main(Path(sys.argv[1]),*[R/tag for tag in sys.argv[2:5]],sys.argv[5],R/sys.argv[6] if len(sys.argv)>6 else None)
