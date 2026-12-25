"""Where verbatim evidence was visible in the saved generation, counted without retokenization."""
from collections import Counter
from bisect import bisect_left
import re
import sys
from pathlib import Path
from . import R,DEV,read,sha,dump,rows,lines,hidden
from .dashboard import checked,math_labels,ORDER,JOBS,bind_hash,header,qid
from .history_review import CONTRASTS
from .signals import OPERATORS
from ..tutor_readout20 import EOS
from ..tutor_harness20.design import tokenizer
from ..dk_teacher128.compare import bootstrap

RULES=R/"错误证据位置.md"

def position(text,quote,ids,decode):
    assert decode(ids)==text
    if not quote.strip():return {"match":"blank"}
    i=text.find(quote)
    if i<0:return {"match":"missing"}
    if text.find(quote,i+1)>=0:return {"match":"repeated"}
    ends=[0]
    for j in range(1,len(ids)):
        a=decode(ids[:j]).rstrip("\ufffd")
        assert text.startswith(a)
        ends.append(len(a))
    ends.append(len(text))
    assert ends==sorted(ends)
    lo=bisect_left(ends,i+1)
    hi=bisect_left(ends,i+len(quote))
    assert 1<=lo<=hi<=len(ids) and quote in decode(ids[:hi])
    ops=[m.group(0) for m in OPERATORS.finditer(text) if m.start()<i+len(quote) and m.end()>i]
    return dict(match="single",first=lo,last=hi,operators=ops)

def stage(a,desc,dev,label):
    p=JOBS[a]
    ref=p/"result/responses.jsonl"
    assert sha(ref)==desc["hash"] and sha(p/"verified.json")==desc["verified"]
    records=[]
    decode=lambda ids:tokenizer().decode(ids,skip_special_tokens=True)
    for i,(x,y) in enumerate(zip(dev,rows(ref),strict=True),1):
        assert x["id"]==y["id"]
        t=y["tokens"]
        z=y["content"]
        assert len(t)<=192 and decode(t)==z
        cap=bool(t) and t[-1] not in EOS
        assert not cap or len(t)==192
        text="image_" not in header(x)
        m=label[bind_hash(qid(x),z)] if text else None
        loc=position(z,m["excerpt"],t,decode) if m and m["main"]=="E" else None
        records.append(dict(i=i,qid=qid(x),n=len(t),at_limit=len(t)==192,unfinished=cap,text_only=text,empty=not bool(t),
                          main=m["main"] if m else None,disclosure=m["disclosure"] if m else None,
                          quote=m["excerpt"] if loc else None,reason=m["reason"] if loc else None,location=loc))
    return records

def stats(items):
    text=[v for v in items if v["text_only"]]
    err=[v for v in text if v["main"]=="E"]
    places=[r["location"] for r in err]
    valid=[v for v in places if v["match"]=="single"]
    def subset(rows):
        return dict(n=len(rows),unfinished=sum(r["unfinished"] for r in rows),empty=sum(r["empty"] for r in rows),
                    at_limit=sum(r["at_limit"] for r in rows))
    return dict(all=subset(items),text=subset(text),errors=subset(err),
                full=subset([r for r in text if r["disclosure"]=="c"]),wrong=subset([r for r in text if r["disclosure"]=="w"]),
                localized=dict(Counter(v["match"] for v in places)),
                ops=sum(bool(v["operators"]) for v in valid),
                op_start8=sum(bool(v["operators"]) and v["first"]<=8 for v in valid),
                from8=sum(v["first"]<=8 for v in valid),
                through={str(c):sum(v["last"]<=c for v in valid) for c in (8,64,128,160)},
                capped_through160=sum(r["unfinished"] and r["location"]["match"]=="single" and r["location"]["last"]<=160 for r in err))

def compare(a,b,scores=None):
    assert len(a)==len(b)==140
    assert [(r["i"],r["qid"]) for r in a]==[(r["i"],r["qid"]) for r in b]
    out={}
    for k in ("both_done","both_capped","new_cap","no_longer_capped"):
        an=[("both_capped" if y["unfinished"] else "new_cap") if x["unfinished"] else
            ("no_longer_capped" if y["unfinished"] else "both_done") for x,y in zip(a,b,strict=True)]
        ix=[i for i,name in enumerate(an) if name==k]
        t=[i for i in ix if a[i]["text_only"]]
        out[k]=dict(n=len(ix),text=len(t),errors_a=sum(a[i]["main"]=="E" for i in t),errors_b=sum(b[i]["main"]=="E" for i in t))
        if scores and k=="both_done":
            ok=[i for i in ix if None not in scores[i]]
            diff=[scores[i][0]-scores[i][1] for i in ok]
            ids=[a[i]["qid"] for i in ok]
            out[k]["official_descriptive"]=dict(n=len(ok),qids=len(set(ids)),
                  mean=sum(diff)/len(diff) if diff else None,ci=bootstrap(diff,ids) if len(diff)>1 else None)
    assert sum(v["n"] for v in out.values())==140
    return out

def main():
    hidden()
    tag,source=sys.argv[1:]
    assert re.fullmatch("[a-z0-9_]+",tag)
    root=checked(source)
    control=read(root/"input.json")
    overlay=read(root/"summary.json")
    label=math_labels(control["labels"])
    dev=rows(DEV)
    data={}
    summary={}
    d=R/tag
    d.mkdir()
    cmp=rows(checked(control["comparison"])/"responses.jsonl") if control.get("comparison") else []
    assert not cmp or [r["id"] for r in cmp]==[r["id"] for r in dev]
    for k,desc in overlay["sources"].items():
        a=stage(k,desc,dev,label)
        t=stats(a)
        base=overlay["groups"][k]["local"]
        assert base["truncated"]==t["all"]["unfinished"] and base["E"]==t["errors"]["n"] and base["n_math"]==t["text"]["n"]==86
        assert base["full"]==t["full"]["n"] and base["wrong_answer"]==t["wrong"]["n"]
        summary[k]=t
        data[k]=a
        lines(d/(k+".jsonl"),a)
        print(k,t["errors"],t["localized"],t["through"],t["ops"])
    contrast={}
    for a,b in CONTRASTS:
        if a not in data or b not in data:continue
        scores=None
        if cmp and a in cmp[0]["responses"] and b in cmp[0]["responses"]:
            scores=[tuple(r["responses"][k]["mean4"] for k in (a,b)) for r in cmp]
        contrast[a+"-"+b]=compare(data[a],data[b],scores)
    dump(d/"summary.json",dict(groups=summary,pairs=contrast))
    dump(d/"verified.json",dict(api=0,gpu=0,plan=sha(RULES),code=sha(Path(__file__)),source=source,
        signed=sha(root/"verified.json"),files={f.name:sha(f) for f in d.iterdir()}))
if __name__=="__main__":main()
