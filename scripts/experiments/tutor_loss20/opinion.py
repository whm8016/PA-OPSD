"""Independent, source-masked reread of paired feedback. All stages offline."""
from collections import Counter
import random
import re
import sys
from pathlib import Path
from . import R,O,sha,rows,read,dump,lines

SRC=O/"tutor_feedback20_20261220_r1/matched_notes01"
LABELS="VCNX"
SEED=20261220
def input_cards(records):
    assert len({x["id"] for x in records})==len(records)
    common=[r for r in records if all(r[k]["kind"]=="used" for k in ["dk","own"])]
    rng=random.Random(SEED)
    rng.shuffle(common)
    deck=[]
    assignments=[]
    for i,r in enumerate(common,1):
        order=["dk","own"]
        rng.shuffle(order)
        assert all(r[k]["code"] in set(LABELS) and r[k]["review"] for k in order)
        deck.append(dict(index=i,**{k:r[k] for k in ("question","visible","counts","draft")},
                         A=r[order[0]]["review"],B=r[order[1]]["review"]))
        assignments.append(dict(index=i,i=r["i"],id=r["id"],A=order[0],B=order[1]))
    return deck,assignments

def dest(tag):
    assert re.fullmatch("opinion[a-z0-9_]+",tag)
    return R/tag

def receipt(p,**more):
    dump(p/"verified.json",dict(**more,code=sha(Path(__file__)),api=0,gpu=0,
         files={x.name:sha(x) for x in p.iterdir() if x.is_file()}))

def check(p):
    v=read(p/"verified.json")
    assert all(sha(p/name)==h for name,h in v["files"].items())
    return v

def source():
    f=SRC/"records.jsonl"
    assert sha(f)==read(SRC/"verified.json")["outputs"][f.name]
    return rows(f)

def stage(tag):
    records=source()
    deck,key=input_cards(records)
    assert len(records)==128 and len(deck)==63
    p=dest(tag)
    p.mkdir()
    lines(p/"review.jsonl",deck)
    lines(p/"order.jsonl",key)
    receipt(p,n=len(deck),seed=SEED,source=sha(SRC/"verified.json"))
    print(tag,len(deck),sha(p/"review.jsonl"))

def parse(text,deck):
    out=[]
    for r,s in zip(deck,text.splitlines(),strict=True):
        i,a,b,why_a,why_b=s.split("\t")
        assert int(i)==r["index"] and a in set(LABELS) and b in set(LABELS)
        assert len(why_a.strip())>=4 and len(why_b.strip())>=4
        out.append(dict(index=int(i),A=a,B=b,why_A=why_a.strip(),why_B=why_b.strip()))
    return out

def lock(tag,stage,filename):
    assert re.fullmatch("opinion[a-z0-9_]+[.]tsv",filename)
    q=dest(stage)
    assert check(q)["n"]==63
    locked=parse((R/filename).read_text("utf-8-sig"),rows(q/"review.jsonl"))
    p=dest(tag)
    p.mkdir()
    lines(p/"answers.jsonl",locked)
    receipt(p,stage=stage,pin=sha(q/"verified.json"),notes=filename,notes_sha=sha(R/filename),n=len(locked))
    print(tag,len(locked),sha(p/"answers.jsonl"))

def agreement(pairs):
    n=len(pairs)
    t=Counter(pairs)
    a=Counter(x for x,y in pairs)
    b=Counter(y for x,y in pairs)
    expected=sum(a[k]*b[k] for k in LABELS)/n**2
    observed=sum(a==b for a,b in pairs)/n
    return dict(n=n,first=dict(a),second=dict(b),cohen=(observed-expected)/(1-expected) if expected<1 else None,
                same=observed,confusion={k:{j:t[k,j] for j in LABELS} for k in LABELS})

def compare(tag,locked):
    p=dest(locked)
    v=check(p)
    q=dest(v["stage"])
    assert check(q)["source"]==sha(SRC/"verified.json") and sha(q/"verified.json")==v["pin"]
    records=source()
    deck,order=input_cards(records)
    assert deck==rows(q/"review.jsonl") and order==rows(q/"order.jsonl")
    byid={r["id"]:r for r in records}
    out=[]
    for x,key in zip(rows(p/"answers.jsonl"),order,strict=True):
        assert x["index"]==key["index"]
        r=byid[key["id"]]
        assert r["i"]==key["i"]
        u=dict(index=x["index"],i=r["i"],id=r["id"],qid=r["qid"])
        for k in ("A","B"):
            j=key[k]
            u[j]=dict(first=r[j]["code"],second=x[k],first_why=r[j]["note"],second_why=x["why_"+k],
                      review=r[j]["review"],both=r[j]["code"]==x[k]=="V")
        out.append(u)
    stats={k:agreement([(r[k]["first"],r[k]["second"]) for r in out]) for k in ("dk","own")}
    pairs=[(r[k]["first"],r[k]["second"]) for r in out for k in ("dk","own")]
    stats.update(overall=agreement(pairs),binary=agreement([("V" if a=="V" else "N","V" if b=="V" else "N") for a,b in pairs]))
    for phase in ["first","second","both"]:
        stats[phase]=dict(Counter("".join("Y" if r[k][phase] in (True,"V") else "N" for k in ["dk","own"]) for r in out))
    assert len(out)==63 and stats["overall"]["n"]==126
    d=dest(tag)
    d.mkdir()
    lines(d/"people.jsonl",out)
    dump(d/"summary.json",stats)
    receipt(d,n=len(out),locked=locked,pin=sha(p/"verified.json"))
    print(tag,stats["first"],stats["second"],stats["both"])

if __name__=="__main__":
    cmd,*args=sys.argv[1:]
    {"stage":stage,"lock":lock,"compare":compare}[cmd](*args)
