"""Verify receipts, emit expert-only or first-step-only CE, preserving unedited controls."""
import json
import re
from collections import Counter
from . import (BASE, DK, ENDPOINT, EOS, MODEL, REF, ROOT, card, dump, encode,
               engine, lines, material, qid, read, rows, sha)
from .call import CALLS, JOB, load_jobs

ARMS = ("fallback","oec","first","full")
BAD = re.compile(r"(?:第\s*\d+\s*题|题号|第\s*[零一二三四五六七八九十]+\s*题|小同学，|<\||\ufffd|question_\d+|段号)")
RAW = re.compile(r"[\[【［]\s*\d")
def gate(test, code):
    if not test:
        raise ValueError(code)


def parse(body, task):
    if body["finish_reason"]!="stop":
        return None,body["finish_reason"]
    try:
        v=json.loads(body["message"]["content"] or "")
        gate(type(v) is dict and set(v)==set("kind at quote why first rest".split()),"fields")
        gate(all(isinstance(v[k],str) for k in ("kind","quote","why","first","rest")),"type")
        gate(v["kind"] in ("修改","保留","未决") and v["why"].strip(),"decision")
        gate(type(v["at"]) is int and 1<=v["at"]<=task["last"],"cut")
        segment=task["parts"][v["at"]-1]
        quote=v["quote"].strip()
        v["bound"]=v["kind"]=="修改" and len(quote)>=2 and quote in segment["text"]
        cont=v["first"]+v["rest"]
        gate(len(v["first"].strip())>=4 and not RAW.search(cont) and not BAD.search(cont),"suffix")
        return v,"ok"
    except json.JSONDecodeError:
        return None,"syntax"
    except ValueError as e:
        return None,str(e)


def verify_calls():
    jobs=load_jobs()
    first=read(ROOT/"tail01"/"plan.json")["first"]
    assert first==32 and len(list(CALLS.glob("*.claim")))==128
    assert len(list(CALLS.glob("*.sent")))==128-first
    events=[]
    for i,t in enumerate(jobs):
        p=CALLS/f"{i:03}"
        claim=p.with_suffix(".claim")
        a=read(claim)
        assert a["jobs"]==JOB and a["messages"]==t["messages"] and a["i"]==i
        assert a["endpoint"]==ENDPOINT and a["model"]==MODEL and a["temperature"]==0
        assert a["extra_body"]=={"thinking":{"type":"disabled"}}
        assert a["max_tokens"]==(2048 if i<first else 6144)
        if i>=first:
            s=read(p.with_suffix(".sent"))
            assert s["claim"]==sha(claim) and s["start"]>=a["reserved"]
        else:
            assert "start" in a and not p.with_suffix(".sent").exists()
        err=p.with_suffix(".error")
        result=p.with_suffix(".json")
        assert err.exists()!=result.exists()
        entry=dict(i=i,claim=sha(claim),cap=a["max_tokens"],response=sha(err if err.exists() else result))
        if err.exists():
            events.append((t,None,dict(**entry,reason="request_error",usage=None)))
            continue
        answer=read(result)
        assert answer["model"]==MODEL and len(answer["choices"])==1
        use={k:answer["usage"][k] for k in ("prompt_tokens","completion_tokens","total_tokens")}
        assert use["total_tokens"]==use["prompt_tokens"]+use["completion_tokens"]
        v,status=parse(answer["choices"][0],t)
        events.append((t,v,dict(**entry,reason=status,usage=use)))
    return events


def backup(row):
    x,d,n,y=row
    content=y["content"]
    gold=encode(content)+[EOS]
    assert EOS not in gold[:-1]
    return {**{key:x[key] for key in ("id","public","prediction","teacher")},
            "content":content,"gold":gold,"keep":[1]*len(gold)}


def target(row,t,v,short):
    x,d,n,_=row
    assert x["id"]==t["id"]
    assert not short or v["bound"]
    p=t["parts"][v["at"]-1]
    pre=d["tokens"][:p["k"]]
    text=d["content"][:p["start"]]
    assert engine().decode(pre,skip_special_tokens=False)==text
    assert not set(REF.findall(text))-set(t["old"])
    assert "".join(m["text"] for m in t["parts"][:v["at"]-1])==text[4:]
    assert not RAW.search(v["first"]+v["rest"])
    # Encode teacher segments separately to keep the first action identical in both arms.
    action=encode(v["first"])
    tail=encode(v["rest"])
    assert action and all(j<151643 for j in pre+action+tail)
    content=text+v["first"]+v["rest"]
    assert engine().decode(pre+action+tail,skip_special_tokens=False)==content
    gold=pre+action+tail+[EOS]
    keep=[0]*len(pre)+[1]*len(action)+[0 if short else 1]*(len(tail)+1)
    assert len(gold)==len(keep) and not any(keep[:len(pre)]) and sum(keep)>0
    return {**{key:x[key] for key in ("id","public","prediction","teacher")},
            "content":content,"gold":gold,"keep":keep}


def combine(row,t,v,decision):
    fallback=backup(row)
    if decision=="X":
        return dict.fromkeys(ARMS,fallback)
    assert decision in ("C","O") and v is not None
    full=target(row,t,v,False)
    out=dict(fallback=fallback,oec=full,first=fallback,full=fallback)
    if decision=="C":
        short=target(row,t,v,True)
        assert short["gold"]==full["gold"] and sum(short["keep"])<sum(full["keep"])
        assert all(a<=b for a,b in zip(short["keep"],full["keep"],strict=True))
        out.update(first=short,full=full)
    return out


def audit(out):
    rows0=material()
    data=verify_calls()
    out.mkdir(exist_ok=False)
    recs=[]
    for (t,v,e),r in zip(data,rows0,strict=True):
        rec={**e,"id":t["id"],"v":v,"qid":qid(r[0]),"old":t["old"]}
        if v:
            z=target(r,t,v,False)
            if v["bound"]:
                target(r,t,v,True)
            rec.update(content=z["content"],cut=z["keep"].index(1))
        recs.append(rec)
    lines(out/"read.jsonl",recs)
    usage={k:sum((e["usage"] or {}).get(k,0) for t,v,e in data)
           for k in ("prompt_tokens","completion_tokens","total_tokens")}
    report=dict(calls=128,retries=0,model=MODEL,endpoint=ENDPOINT,fit=128,training_seed=42,gateway_seed=None,base=BASE,
        reason=dict(Counter(e["reason"] for t,v,e in data)),
        limits={cap:dict(Counter(e["reason"] for t,v,e in data if e["cap"]==cap)) for cap in (2048,6144)},
        usage=usage,bound=sum(bool(v and v["bound"]) for t,v,e in data),
        read_sha=sha(out/"read.jsonl"),source=sha(__file__))
    dump(out/"verified.json",report)
    print(report)


def pack(audit_dir,decision_file,out):
    ref=read(audit_dir/"verified.json")
    assert sha(audit_dir/"read.jsonl")==ref["read_sha"]
    recs=rows(audit_dir/"read.jsonl")
    decisions={}
    for line in decision_file.read_text("utf8").splitlines():
        idx,action,reason=line.split(maxsplit=2)
        i=int(idx)
        assert i not in decisions and reason and action in ("C","O","X")
        decisions[i]=(action,reason)
    data=verify_calls()
    assert set(decisions)=={e["i"] for t,v,e in data if v}
    out.mkdir(exist_ok=False)
    output={k:[] for k in ARMS}
    details=[]
    for i,(r,(task,v,e),rec) in enumerate(zip(material(),data,recs,strict=True)):
        assert i==rec["i"]==task["i"] and rec["id"]==r[0]["id"]
        assert rec["v"]==v and rec["response"]==e["response"]
        code,why=decisions.get(i,("X",e["reason"]))
        combo=combine(r,task,v,code)
        for k,z in combo.items():
            output[k].append(z)
        details.append(dict(i=i,id=r[0]["id"],decision=code,why=why,at=v["at"] if v else None,
                            bound=bool(v and v["bound"]),cut=rec.get("cut"),
                            selected={k:sum(z["keep"]) for k,z in combo.items()},
                            raw_ids={k:REF.findall(z["content"]) for k,z in combo.items()}))
    lines(out/"index.jsonl",details)
    original=DK/"demo01/result/rollouts.jsonl"
    assert sha(original)=="69ba465620dc82b699769cbf5f12609f43040c5ea0334f3a1efd77b6dfcb8cd7"
    assert all(x["id"]==d["id"] and x["gold"]==d["tokens"]
               for x,d in zip(output["fallback"],rows(original),strict=True))
    info={}
    for k,ls in output.items():
        path=out/(k+".jsonl")
        lines(path,ls)
        assert rows(path)==ls and len(ls)==128
        used=[i for i,z in enumerate(ls) if z!=output["fallback"][i]]
        info[k]=dict(sha=sha(path),rows=len(ls),expert=len(used),fallback=len(ls)-len(used),
                     supervision=sum(sum(x["keep"]) for x in ls),
                     fallback_raw_id=sum(bool(d["raw_ids"][k]) for i,d in enumerate(details) if i not in used),
                     masked_id_in_prefix=sum(bool(details[i]["raw_ids"][k]) for i in used),
                     max_gold=max(len(z["gold"]) for z in ls),
                     prefix_exceeds_greeting=sum(details[i]["cut"]>3 for i in used))
    assert info["first"]["expert"]==info["full"]["expert"]
    report=dict(audit=sha(audit_dir/"verified.json"),decisions=sha(decision_file),source=sha(__file__),prior_demo_tokens=sha(original),
                count=dict(Counter(d["decision"] for d in details)),arms=info,index=sha(out/"index.jsonl"))
    dump(out/"verified.json",report)
    print(report)
