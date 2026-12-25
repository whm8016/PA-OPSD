"""Offline reading copy. Validate signed inputs, never regenerate text or scores."""
import json
import re
import sys
from pathlib import Path
from . import W, P, R, read, rows, sha, dump, cards
from .readings import PRE, check_reader, ARMS
from .ending import confirm

TEMPLATE=Path(__file__).with_name("cases.html")
STOP=R/"ending01"
TWO=R/"tworeads01"


def encode(obj):
    return (json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False)
            .replace("&","\\u0026").replace("<","\\u003c").replace(">","\\u003e")
            .replace("\u2028","\\u2028").replace("\u2029","\\u2029"))


def cut_text(case):
    txt=case["old"]
    prefix=case["retained"]
    phrase=case["anchor"]["phrase"]
    pos=case["start"]
    assert phrase and txt.startswith(prefix) and len(prefix)<=pos
    assert txt.index(phrase)==pos and txt.count(phrase)==1
    assert pos<=case["anchor"]["offset"]<pos+len(phrase)
    return [prefix,txt[len(prefix):pos],phrase,txt[pos+len(phrase):]]


def reader_vote(x):
    tag=x["tag"]
    assert re.fullmatch("[RPU][01]{4}",tag) and x["reason"].strip()
    assert x["strict"]==(tag=="R1000")
    return dict(tag=tag,why=x["reason"],ok=x["strict"])


def assemble():
    w=read(W/"verified.json")
    p=read(P/"verified.json")
    assert w["ok"] and not w["smoke"] and w["n"]==37
    assert w["steps"]==w["api"]==p["steps"]==p["api"]==0
    for file,key in [("cases.jsonl","cases"),("result/rewrites.jsonl","raw"),("result/done.json","done")]:
        assert sha(W/file)==w[key]
    assert all(sha(W/f)==h for f,h in w["blind"]["files"].items())
    assert sha(P/"panel.jsonl")==p["panel"]
    for f in (STOP,TWO):
        assert all(sha(f/k)==v for k,v in read(f/"verified.json")["files"].items())
    before=read(PRE)
    blind=rows(W/"blind.jsonl")
    assert sha(W/"blind.jsonl")==before["blind"]
    _,u,s1=check_reader(1,blind,before)
    _,v,s2=check_reader(2,blind,before)
    assert read(TWO/"input.json")["readers"]==[s1,s2]
    end=rows(STOP/"ending.jsonl")
    cases=rows(W/"cases.jsonl")
    rep=rows(W/"result/rewrites.jsonl")
    stops=read(W/"result/done.json")["stops"]
    source=rows(P/"panel.jsonl")
    cards(source,cases)
    assert len(cases)==len(rep)==37
    assert len(end)==len(u)==len(v)==185
    article=[]
    for i, (x,r) in enumerate(zip(cases,rep,strict=True)):
        original=x["original_i"]
        pieces=cut_text(x)
        assert x["i"]==i and x["cut"]+x["remaining"]==192
        arms={}
        for offset,arm in enumerate(ARMS):
            j=len(ARMS)*i+offset
            a,b=u[j],v[j]
            raw=r["outputs"][arm]
            assert a["original_i"]==original and a["arm"]==arm and a["qid"]==x["qid"]
            assert confirm(a,b,raw,stops)==end[j]
            assert a["words"]<=x["remaining"]
            fallback=bool(arm in ("own","dk") and not x[arm])
            if fallback:
                assert raw["tokens"]==r["outputs"]["generic"]["tokens"]
                assert x["comments"][arm]==x["comments"]["generic"] and not a["active"]
            assert a["clean"]==x["clean"] and a["both"]==(x["own"] and x["dk"])
            arms[arm]=dict(note=x["comments"][arm],fallback=fallback,answer=raw["content"],
                           hint=a["hint"],exposed=a["exposed"],eos=end[j]["ended"],words=a["words"],
                           first=reader_vote(a),second=reader_vote(b))
        article.append(dict(index=original,qid=x["qid"],image=x["image"],question=x["question"],
                            old=pieces,why=x["evidence"],cut=x["cut"],remaining=x["remaining"],
                            clean=x["clean"],both=x["own"] and x["dk"],arms=arms))
    assert len({a["index"] for a in article})==37 and len({a["qid"] for a in article})==26
    assert sum(bool(a["image"]) for a in article)==15
    stat=read(TWO/"summary.json")
    for k,g in stat["counts"].items():
        tests=[a for a in article if k=="main" or (a["clean"] and (k=="clean" or a["index"] not in (59,90)))]
        for arm in ARMS:
            zz=[t["arms"][arm] for t in tests]
            y=g[arm]
            assert len(tests)==y["n"]
            assert all(sum(r[m]["ok"] for r in zz)==y[m] for m in ("first","second"))
            assert sum(r["first"]["ok"] and r["second"]["ok"] for r in zz)==y["both"]
    pins=[W/"verified.json",P/"verified.json",TWO/"verified.json",STOP/"verified.json",
          W/"score01/verified.json",W/"score02/verified.json",Path(__file__),TEMPLATE]
    return article,{str(f):sha(f) for f in pins}


def write(tag):
    data,pins=assemble()
    tmpl=TEMPLATE.read_text("utf8")
    assert tmpl.count("@@RECORDS@@")==1
    html=tmpl.replace("@@RECORDS@@",encode(data))
    assert json.loads(html.split('id="records">',1)[1].split('</script>',1)[0])==data
    assert not any(x["id"] in html for x in rows(W/"cases.jsonl"))
    dest=R/tag
    dest.mkdir()
    dump(dest/"inputs.json",pins)
    (dest/"错稿怎么改.html").write_text(html,"utf8")
    (dest/"run.log").write_text("37 prompts / 185 suffixes / 171 unique entries checked against both locked readings and recorded token sequences.","utf8")
    dump(dest/"verified.json",dict(n=37,groups=5,steps=0,api=0,gpu=0,files={f.name:sha(f) for f in dest.iterdir()}))
    print(dest, len(html))


if __name__=="__main__":
    assert __debug__ and len(sys.argv)==2 and re.fullmatch("[a-z0-9_]+",sys.argv[1])
    write(sys.argv[1])
