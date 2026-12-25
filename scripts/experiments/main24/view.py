"""Local, self-contained case viewer. Only texts and per-response facts, no user identifiers."""
import json
import math
from pathlib import Path
import re
import sys
from statistics import mean

from ..dk_joint42 import card, header, qid
from ..tutor_harness20.design import tokenizer
from . import DEV, FIT, HERE, OLD, R, dump, read, rows, sha, verify_plan
from . import baseline, fast, feedback, readout


def question(row, i):
    body=header(row)
    public=card(row)
    items=public["可引用历史"]
    correct,total=public["同题型相关历史"]
    assert 0<=correct<=total<=public["相关作答数"]
    assert 0<=correct<=public["正确数"]<=public["相关作答数"]
    profile=dict(n=public["相关作答数"],right=public["正确数"],similar=total,common=correct,
                 gap=public["距最近相关作答天数"])
    def clean(text):
        return re.sub(r"\n时间: [^\n]+","",text)
    former=[]
    for item in items:
        a,body_text=item.split("\n",1)
        code=re.fullmatch(r"\[(\d+)\]",a)[1]
        stem,status=clean(body_text).rsplit("\n结果: ",1)
        assert status in ("正确","错误")
        former.append(dict(q=code,body=stem,correct=status=="正确"))
    stem=clean(body.split("\n",1)[1]).split("\n结果: ")[0].removeprefix("["+str(qid(row))+"]\n")
    assert not re.search(r"\d{4}-\d\d-\d\dT\d\d:", stem)
    strategy=row["public"][-1]["content"].split("教学策略：")[-1].splitlines()[0]
    return dict(i=i,q=qid(row),stem=stem,former=former,image="image_" in body,
                prediction=row["prediction"],strategy=strategy,profile=profile)


def check_result(source, target):
    meta=read(source/"verified.json")
    assert meta["data"]==sha(source/"paired.jsonl")
    assert meta["probe"]==sha(target/"verified.json")
    assert read(target/"verified.json")["sha"]==sha(target/"result/measurements.jsonl")


def prepare_probe(source,target):
    check_result(source,target)
    feedback.checked()
    tok=tokenizer()
    comp=[v for v in rows(source/"paired.jsonl") if v["control"]=="generic"]
    data=[]
    for x,old,t,note,v,z in zip(rows(FIT),rows(OLD/"result/rollouts.jsonl"),rows(feedback.F/"probe.jsonl"),
            rows(feedback.F/"review.jsonl"),rows(target/"result/measurements.jsonl"),comp,strict=True):
        assert x["id"]==old["id"]==t["id"]==note["id"]==v["id"]==z["id"]
        i=z["i"]
        assert i==len(data)+1
        assert t["sample"]==old["tokens"] and old["response"]==tok.decode(t["sample"],skip_special_tokens=False)
        marked=[]
        path=v["conditions"]
        for m in z["markers"]:
            a,b=m["char"]
            assert old["response"][a:b]==m["quote"]
            tokens=[]
            for p in range(m["start"],m["end"]):
                seq=t["sample"][p]
                fragment=tok.decode([seq],skip_special_tokens=False)
                if "�" in fragment:
                    fragment="字节片段 "+str(seq)
                lp=[path[k]["sample"]["lp"][p] for k in ("clean","generic","feedback")]
                tokens.append(dict(position=p+1,word=fragment,prob=[math.exp(c) for c in lp],change=lp[2]-lp[1]))
            assert abs(mean(tt["change"] for tt in tokens)-m["delta"])<1e-6
            marked.append(dict(kind=m["kind"],quote=m["quote"],reason=m["reason"],tokens=tokens,
                               delta=m["delta"],char=m["char"]))
        original,public=x["teacher"][1]["content"],x["public"][1]["content"]
        full,norm=[t["prompts"][k][1]["content"] for k in ("feedback","generic")]
        assert original.startswith(public) and full.startswith(original) and norm.startswith(original)
        extra=full[len(original):]
        assert extra.endswith(note["addition"]) and bool(extra)==bool(marked)
        data.append(dict(question(x,i),draft=old["response"],markers=marked,bad=z["bad"],good=z["good"],
                         capped=len(old["tokens"])==192,end=old["tokens"][-1] in (151645,151643),
                         question=note["tail"]["fragment"],teacher=original[len(public):].strip(),
                         feedback=extra.strip(),generic=norm[len(original):].strip(),demo=x["content"]))
    assert len(data)==128 and sum(bool(d["markers"]) for d in data)==79
    return data


def experiments(tag,mode):
    if tag=="-":
        return {}
    assert re.fullmatch("[a-z]+[0-9]+",tag)
    path=R/tag
    cfg=read(path/"binding.json")
    assert cfg["mode"]==mode and cfg["rule"]==sha(readout.RULE)
    proof=read(path/"verified.json")
    assert proof["source"]==sha(path/"binding.json") and proof["lock"]==sha(path/"lock.json")
    reports=readout.audit(path)
    data={}
    for name,marks in reports.items():
        assert proof["hashes"][name]==sha(path/(name+".jsonl"))
        actual=rows(Path(cfg["paths"][name]))
        assert all(x["id"]==y["id"] for x,y in zip(marks,actual,strict=True))
        data[name]=[(x,y["content"],None) for x,y in zip(marks,actual,strict=True)]
    return data


def prepare_replies(tag,mode):
    data={}
    if mode=="dev":
        base=baseline.retrieval()
        assert sha(baseline.RESP)==read(baseline.DEST/"verified.json")["records"]
        gold=rows(baseline.RESP)
        for name,orig in baseline.PAST.items():
            data[name]=[]
            for x,y in zip(base[name],gold,strict=True):
                assert x["id"]==y["id"] and x["scores"]==y[orig]["scores"]
                data[name].append((x,y[orig]["content"],x["content"]))
    fresh=experiments(tag,mode)
    for key,items in fresh.items():
        if mode=="dev" and key in ("M0b","M1b","M2b"):
            name=key[:-1]
            original=data[name]
            assert all(mark["id"]==o[0]["id"] and body==o[1]
                       for (mark,body,_),o in zip(items,original,strict=True))
            data[name]=[(mark,body,o[2]) for (mark,body,_),o in zip(items,original,strict=True)]
        else:
            assert key not in data
            data[key]=items
    if not data:
        return []
    public=rows(DEV if mode=="dev" else FIT)
    assert all(len(p)==len(public) for p in data.values())
    records=[]
    for i,v in enumerate(public,1):
        replies={}
        for key in data:
            mark,answer,score=data[key][i-1]
            assert v["id"]==mark["id"] and i==mark["i"]
            replies[key]=dict(text=answer,flags=mark["code"],cause=mark.get("cause","-"),
                              score=score,limit=bool(mark["local"]["cap"]),
                              **{k:bool(mark["local"][k]) for k in ("grounded","step","assertion","cites","outside")})
        records.append(dict(question(v,i),replies=replies))
    if mode=="fast":
        for item,review in zip(records,rows(fast.LOCKED/"review.jsonl"),strict=True):
            item["trigger"]=review["triggered"]
            item["primary"]=review["triggered"] and review["cross"]
    else:
        ref=R/"boundary01"
        assert read(ref/"verified.json")["rows"]==sha(ref/"overlap.jsonl")
        for item,detail,base in zip(records,rows(ref/"overlap.jsonl"),public,strict=True):
            assert detail["id"]==base["id"] and detail["q"]==item["q"]
            item["isolated"]=detail["strict"]
    return records


def payload(dev,trial):
    verify_plan()
    return dict(probe=prepare_probe(R/"teacher01",R/"deskprobe_fit51"),
                dev=prepare_replies(dev,"dev"),fast=prepare_replies(trial,"fast"),
                reread=dev!="-" and "M2b" in read(R/dev/"binding.json")["paths"],
                lesson=fast.LESSON,general=fast.GENERAL)


def to_js(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c").replace(
        "\u2028","\\u2028").replace("\u2029","\\u2029")


def build(tag,dev="-",trial="-"):
    assert re.fullmatch("viewer[0-9]+",tag)
    home=R/tag
    home.mkdir()
    db=payload(dev,trial)
    template=HERE/"cases.html"
    source=template.read_text("utf8")
    needle="/*records*/null"
    assert source.count(needle)==1
    encoded=to_js(db)
    assert json.loads(encoded)==db
    for row in rows(FIT)+rows(DEV):
        assert row["id"] not in encoded
    path=home/"逐题核对.html"
    path.write_text(source.replace(needle,encoded),encoding="utf8",newline="\n")
    info=dict(out=sha(path),template=sha(template),script=sha(__file__),dev=dev,trial=trial,
              probe=sha(R/"teacher01/verified.json"),previous=sha(baseline.DEST/"verified.json"),
              rows={k:len(db[k]) for k in ("probe","dev","fast")},api=0)
    dump(home/"build.json",info)
    print(info["rows"],flush=True)


if __name__=="__main__":
    build(*sys.argv[1:])
