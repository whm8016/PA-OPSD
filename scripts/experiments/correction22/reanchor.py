"""Post-hoc reuse test. No API, optimizer, logits or training labels are written."""
import sys,re,statistics
from pathlib import Path
CODE=Path(__file__)
from collections import Counter
from . import R,P,ARMS,read,rows,dump,lines,sha,hidden,header,card,qid
from .decisions import audit
from .edit import decode,encode,EOS,normalized
from .panel import first_difference

SPEC=R/"退回称呼实验.md"
HELLO="小同学，"
RATING={"Y":"成立且能独立推进","I":"依赖缺失图片","M":"数学或条件有误","H":"历史无据",
        "A":"代答","D":"没有有效动作","P":"仍依赖已删前文或语病","V":"未决"}

def trim(fix):
    return re.sub(r"^[，,]?\s*(?:[1-9][.、](?!\d)\s*)?","",fix.strip()).strip()

def recut(draft,fix,previous,codes=(),problem=""):
    t=draft["content"]; ids=draft["tokens"]
    if not t.startswith(HELLO):return {"status":"no_address"}
    piece=trim(fix)
    if not normalized(piece):return {"status":"empty"}
    possible=set(re.findall(r"(?<!\d)\d{2,}(?!\d)",piece))&set(codes)
    stated=set(re.findall(r"(?<!\d)\d{2,}(?!\d)",problem))
    if possible-stated:return {"status":"possible_id","numbers":sorted(possible-stated)}
    proposed=HELLO+piece
    keep=0
    for j in range(1,len(ids)+1):
        p=decode(ids[:j])
        if "\ufffd" not in p and proposed.startswith(p):keep=j
    prefix=decode(ids[:keep])
    if not prefix.startswith(HELLO):return {"status":"edge"}
    new=ids[:keep]+encode(proposed[len(prefix):])
    k=first_difference(ids,new)
    if k is None or normalized(t).startswith(normalized(proposed)):return {"status":"no_change"}
    if k>=previous:return {"status":"not_earlier","k":k}
    if any(i in (151643,151644,EOS) for i in new) or ids[k] in (151643,151644,EOS):
        return {"status":"special"}
    if len(new)>256 or decode(new)!=proposed:return {"status":"bad_text"}
    assert k==keep and new[:k]==ids[:k] and new[k]!=ids[k]
    return dict(status="read",k=k,old=decode([ids[k]]),new=decode([new[k]]),
        before=prefix,proposed=proposed,goal=new,conditional_tokens=len(new)-k,
        earlier=previous-k,old_token=ids[k],new_token=new[k])

def build(folder):
    fit=rows(P/"fit.jsonl")
    logs=audit(folder)
    changes=[u for u in logs if u["proposal"]]
    result=[]
    for z in changes:
        if z["verdict"]!="P":continue
        i=z["i"];x=fit[i];a=z["proposal"]
        source=folder/"live"/("%02d"%z["step"])/"tasks.json"
        t=read(source)[i%4];assert t["i"]==i and x["id"]==t["id"]
        nums=[qid(x)]+[v.splitlines()[0][1:-1] for v in card(x)["可引用历史"]]
        problem=header(x).split("知识点:")[0].split("\n",1)[-1]
        local=recut(t["draft"],a["fix"],a["k"],nums,problem)
        result.append(dict(arm=z["arm"],i=i,step=z["step"],question=z["q"],type=a["type"],
               key=z["key"],reason=z["reason"],fix=a["fix"],image=z["image"],prior=a["k"],source=sha(source),**local))
    assert len(logs)==128
    return result,dict(n=len(logs),candidate=len(changes),P=len(result),accepted=sum(z["accepted"] for z in changes),
                       statuses=dict(Counter(z["status"] for z in result)),to_read=sum(x["status"]=="read" for x in result))

def prepare(dest,labels):
    dest.mkdir()
    files={};counts={};inputs={}
    for name in labels:
        assert re.fullmatch(r"(ce|mix|kl)_fit[0-9]+",name)
        k=name.split("_")[0]
        assert k not in files
        candidate,counts[k]=build(R/name)
        f=dest/(k+".jsonl");lines(f,candidate)
        files[k]=sha(f)
        inputs[name]=sha(R/name/"verified.json")
    dump(dest/"verified.json",dict(steps=0,api=0,inputs=inputs,files=files,counts=counts,
              spec=sha(SPEC),code=sha(CODE)))
    print(counts)

def recover(src):
    cfg=read(src/"verified.json")
    assert sha(SPEC)==cfg["spec"] and sha(CODE)==cfg["code"]
    assert all(sha(R/k/"verified.json")==h for k,h in cfg["inputs"].items())
    result={}
    for k,h in cfg["files"].items():
        f=src/(k+".jsonl")
        assert sha(f)==h
        result[k]=rows(f)
        assert len(result[k])==cfg["counts"][k]["P"]
    return cfg,result

def mark(src,k,notes):
    _,entries=recover(src)
    required={x["i"]:x for x in entries[k] if x["status"]=="read"}
    labels={}
    for ln in notes.strip().splitlines():
        x=re.fullmatch(r"(\d+)([YIMHADPV])\s+(.{5,})",ln.strip())
        assert x,ln
        i=int(x[1]);assert i not in labels and i in required
        labels[i]=dict(i=i,key=required[i]["key"],code=x[2],note=x[3])
    assert set(labels)==set(required),(sorted(set(required)-labels.keys()),sorted(set(labels)-required.keys()))
    lines(src/(k+"_notes.jsonl"),list(labels.values()))
    print(k,len(labels),Counter(x["code"] for x in labels.values()))

def summary(dest,dirs):
    dest.mkdir()
    data={};notes={};stats={};hashes={}
    for tag in dirs:
        src=R/tag;cfg,entries=recover(src)
        hashes[tag]=sha(src/"verified.json")
        for k,arr in entries.items():
            assert k not in data
            name=src/(k+"_notes.jsonl")
            hashes[tag+"/"+name.name]=sha(name)
            matches={x["key"]:x for x in rows(name)}
            assert set(matches)=={x["key"] for x in arr if x["status"]=="read"}
            for x in arr:
                if x["status"]!="read":continue
                z=matches[x["key"]]
                assert z["code"] in RATING and z["i"]==x["i"]
                if x["key"] in notes:assert notes[x["key"]]["code"]==z["code"]
                notes[x["key"]]=z
                x.update(code=z["code"],note=z["note"])
            good=[x for x in arr if x.get("code")=="Y"]
            stats[k]=dict(**cfg["counts"][k],labels=dict(Counter(x["code"] for x in matches.values())),
              usable=len(good),usable_math=sum(x["type"]=="数学" for x in good),indices=[x["i"] for x in good],
              old_k=[x["prior"] for x in good],new_k=[x["k"] for x in good],
              new_word=dict(Counter(x["new"] for x in good)),
              earlier_median=statistics.median(x["earlier"] for x in good) if good else None)
            data[k]=arr
            lines(dest/(k+".jsonl"),arr)
    assert set(data)==set(ARMS)
    good=set(x["i"] for x in notes.values() if x["code"]=="Y")
    dump(dest/"verified.json",dict(steps=0,api=0,trained=False,used_teacher=False,inputs=hashes,
         counts=stats,usable_people=len(good),usable_unique=sum(x["code"]=="Y" for x in notes.values()),
         overlaps={k+"-"+a:sorted(set(v["indices"])&set(u["indices"])) for k,v in stats.items() for a,u in stats.items() if k>a},
         files={k:sha(dest/(k+".jsonl")) for k in stats}))
    print({k:v["usable"] for k,v in stats.items()},len(good))

if __name__=="__main__":
    mode,tag,*args=sys.argv[1:];assert tag.isalnum()
    if mode=="mark":mark(R/tag,args[0],sys.stdin.read())
    else:
        hidden()
        if mode=="prepare":prepare(R/tag,args)
        elif mode=="summary":summary(R/tag,args)
        else:raise ValueError(mode)
