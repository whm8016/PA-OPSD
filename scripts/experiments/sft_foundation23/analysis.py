"""Paired comparisons by student and 92 current-question clusters, not independent answer bootstrap."""
import csv,sys,math,re
from collections import Counter
from statistics import mean
import numpy as np
from .common import *
from .grade import FIELDS,source,LEDGER,budget,token,deck

OLD={"v4_old":(V/"score01/results.jsonl",V4/"generate/responses.jsonl"),
     "a_old":(O/"nightGrade01/A.results.jsonl",A/"responses.jsonl")}
def get_paths(tag):
    if tag in OLD:return OLD[tag]
    if tag in ["v4_public","v4_oracle","a_public","a_oracle"]:
        path=R/"grade02"
    elif tag=="v4cycle02e4" and (R/"content01/final_group.json").exists():
        entry=read(R/"content01/final_group.json")
        path=R/entry["path"]/tag
        assert sha(path/(tag+".verified.json"))==entry["receipt"]
    else:
        path=R/("grade04" if (R/"grade04"/tag).exists() else "grade03")/tag
    score=path/(tag+".results.jsonl")
    assert read(path/(tag+".verified.json"))["sha"]==sha(score)
    return score,source(tag)

def profile(tag):
    return "A" if tag.startswith("a") else "V4"

def summary(scores,answers):
    no_eos=sum(y["tokens"][-1] not in EOS for y in answers)
    sizes=[len(y["tokens"]) for y in answers]
    return dict(n=len(answers),graded=int(np.isfinite(scores[:,-1]).sum()),empty=sum(not y["content"].strip() for y in answers),
           mean=np.mean(scores,axis=0).tolist() if np.isfinite(scores).all() else [None]*6,
           length=mean(sizes),maxlength=max(sizes),no_eos=no_eos,over192=sum(n>192 for n in sizes),
           greeting=sum(y["content"].startswith("小同学") for y in answers),opening=sum(y["content"].startswith("小同学，之前") for y in answers),
           old_words=sum(bool(re.search("之前|上次|以前|那道|曾经|做过|做对过|做错过|还记得|原来做",y["content"])) for y in answers),
           anchor=sum(bool(re.search("刚才",y["content"])) for y in answers),
           numbered=sum(bool(re.search(r"[\[【]\d{2,5}[\]】]|(?:题号|第)\s*\d{2,5}\s*题",y["content"])) for y in answers),
           overall_fields=FIELDS+["overall_score","Content"])
def compare(x,y,question,mask):
    q=np.array(question)
    a=(x-y)[mask]
    _,indices=np.unique(q[mask],return_inverse=True)
    n=len(a)
    k=int(indices.max())+1
    rng=np.random.default_rng(42)
    weight=rng.multinomial(k,np.ones(k)/k,size=20000)
    total=weight@np.bincount(indices)
    distribution=(weight@np.bincount(indices,weights=a[:,-1]))/total
    return dict(n=n,clusters=k,effect=np.mean(a,axis=0).tolist(),ci=np.quantile(distribution,[.025,.975]).tolist(),
                wins=int((a[:,-1]>0).sum()),ties=int((a[:,-1]==0).sum()),losses=int((a[:,-1]<0).sum()))

def main(out,extra):
    tags=["v4_old","v4_public","v4_oracle","a_old","a_public","a_oracle"]+extra
    check,refs=deck.source()
    official=gold()
    dev={v:rows(dataset(v)/"dev.jsonl") for v in ["A","V4"]}
    fixed=dev["V4"]
    q=[z["public"][1]["content"].splitlines()[1] for z in fixed]
    assert len(set(q))==92 and list(official.keys()) and len(official)==len(q)==140
    dest={};results={};raw={};facts=[];diag={}
    for tag in tags:
        path,answers=get_paths(tag)
        rec=rows(path)
        replies=rows(answers)
        dv=dev[profile(tag)]
        scores=[]
        classes=sorted(set(i["diagnosis"] for i in official.values()))
        cm=np.zeros((4,4),dtype=int)
        for i,(r,y,x) in enumerate(zip(rec,replies,dv,strict=True)):
            assert r["id"]==y["id"]==x["id"]==fixed[i]["id"]
            g=official[x["id"]]
            assert r["pred"]==check._norm_text(y["content"]) and r["gold"]==check._norm_text(g["content"])
            p=oracle({k:x[k] for k in ("id","public","prediction")},g) if tag.endswith("_oracle") else x
            assert y["prompt"]==prompt(p["public"]) and p["prediction"]==y["prediction"]
            cm[classes.index(g["diagnosis"]),classes.index(y["prediction"])]+=1
            assert r["key"]==deck.bind(check,r["pred"],r["gold"])==r["result"]["key"]
            marks=r["result"].get("scores")
            if marks:
                assert all(1<=marks[k]<=5 for k in FIELDS+["overall_score"])
                vals=[marks[k] for k in FIELDS+["overall_score"]]
                scores.append(vals+[mean(vals[:4])])
            else:
                assert tag in {"mix01","v4cycle02e4"} and r["result"]["key"]==r["key"]
                scores.append([None]*6)
            facts.append([tag,i+1,q[i],x["id"],g["diagnosis"],y["prediction"],len(y["tokens"]),y["tokens"][-1] in EOS,
                          *scores[-1],y["content"]])
        assert len(scores)==140
        hits=np.diag(cm)
        diag[tag]=dict(classes=classes,matrix=cm.tolist(),n=140,correct=int(hits.sum()),support=cm.sum(axis=1).tolist(),
                       recall=(hits/cm.sum(axis=1)).tolist(),macro=float(np.mean(2*hits/(cm.sum(axis=1)+cm.sum(axis=0)))))
        raw[tag]=replies
        results[tag]=np.array(scores,dtype=float)
        dest[tag]=dict(**summary(results[tag],replies),path=answers.as_posix(),source=sha(answers),scores=sha(path))
        if tag=="mix01":
            assert dest[tag]["graded"]==12 and dest[tag]["mean"]==[None]*6
        print(tag,dest[tag]["mean"][-1],dest[tag]["graded"],dest[tag]["no_eos"],flush=True)
    comps={}
    for tag in tags:
        if tag.endswith("_old") or dest[tag]["graded"]<140:continue
        control=("a" if profile(tag)=="A" else "v4")+("_old" if tag.endswith("_public") else "_public")
        a,b=results[tag],results[control]
        key=tag+"-"+control
        comps[key]=compare(a,b,q,np.ones(140,dtype=bool))
        if tag.endswith(("_public","_oracle")):
            modified=np.array([y["tokens"][-1] not in EOS if tag.endswith("_public") else y["prediction"]!=u["prediction"]
                        for y,u in zip(raw[control],raw[tag],strict=True)])
            assert np.array_equal(a[~modified],b[~modified])
            comps[key]["affected"]=compare(a,b,q,modified)
            comps[key]["changed_text"]=sum(y["content"]!=u["content"] for y,u in zip(raw[control],raw[tag],strict=True))
        print(key,round(comps[key]["effect"][-1],4),[round(v,4) for v in comps[key]["ci"]],flush=True)
    calls,retries=budget(LEDGER/"calls")
    assert calls<=1000 and retries<=44
    dump(out/"summary.json",dict(runs=dest,pairs=comps,diagnosis=diag,calls=calls,retries=retries,usage=token(LEDGER/"calls")))
    with (out/"answers.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["组别","序号","当前题","键","官方诊断","实际输入诊断","词元数","EOS","历史","策略","连贯","易懂","独立总评","四维平均","首答"]);w.writerows(facts)
if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2:])
