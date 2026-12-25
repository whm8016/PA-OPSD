"""Reuse prior blind reading only for the identical person, number and sentence."""
from pathlib import Path
import re
import sys
from . import R, read, rows, lines, dump, sha
from .history_review import rate


def check_dir(tag):
    assert re.fullmatch(r"[a-z0-9_]+", tag)
    path=R/tag
    v=read(path/"verified.json")
    assert all(sha(path/k)==h for k,h in v["files"].items())
    return path


def merge(deck, labels):
    known={}
    for batch in labels:
        for x in batch:
            t=x["key"]
            if t in known:
                assert x["code"]==known[t]["code"], "incompatible prior readings"
            known[t]=x
    todo=[]
    kept=[]
    assert len(set(x["key"] for x in deck))==len(deck)
    for i,x in enumerate(deck,1):
        assert x["index"]==i
        y=known.get(x["key"])
        if y is None:
            todo.append({**x,"index":len(todo)+1,"parent_index":i})
            continue
        assert all(x[k]==y[k] for k in ("qid","num","sentence","prior","same"))
        assert y["code"] in "CPNU" and y["quote"].strip() and y["quote"] in x["sentence"]
        kept.append({**x,"code":y["code"],"quote":y["quote"]})
    return todo,kept


def stage(tag, source, history):
    assert re.fullmatch(r"[a-z0-9_]+",tag)
    p=R/tag
    p.mkdir()
    src=check_dir(source)
    deck=rows(src/"review.jsonl")
    todo,kept=merge(deck,[rows(check_dir(t)/"labels.jsonl") for t in history])
    lines(p/"review.jsonl",todo)
    lines(p/"kept.jsonl",kept)
    meta=dict(source=source,known=history,total=len(deck),new=len(todo),kept=len(kept),
              pins={k:sha(R/k/"verified.json") for k in [source,*history]},
              files={q.name:sha(q) for q in p.iterdir()},code=sha(Path(__file__)),api=0,gpu=0)
    dump(p/"verified.json",meta)
    print(tag,len(kept),"prior",len(todo),"new")


def finalize(tag, staged, path):
    assert re.fullmatch(r"[a-z0-9_]+",tag) and Path(path).name==path
    p=check_dir(staged)
    v=read(p/"verified.json")
    assert all(sha(check_dir(t)/"verified.json")==h for t,h in v["pins"].items())
    dest=R/tag
    dest.mkdir()
    codes={x["index"]:(x["code"],x["quote"]) for x in rows(p/"kept.jsonl")}
    rec=(R/path).read_text("utf-8-sig").splitlines()
    assert rec[0]=="# "+sha(p/"review.jsonl")
    for x,k in zip(rows(p/"review.jsonl"),rec[1:],strict=True):
        i,c,quote=k.split("\t")
        assert int(i)==x["index"] and c in {"C","P","N","U"} and quote.strip() and quote in x["sentence"]
        j=x["parent_index"]
        assert j not in codes
        codes[j]=(c,quote)
    assert set(codes)==set(range(1,1+v["total"]))
    file=dest/"complete.tsv"
    out=["# "+sha(R/v["source"]/"review.jsonl")]
    out.extend("\t".join([str(i),*codes[i]]) for i in sorted(codes))
    file.write_text("\n".join(out)+"\n",encoding="utf-8")
    rate(dest,v["source"],file.relative_to(R))
    dump(dest/"verified.json",dict(api=0,gpu=0,steps=0,staged=staged,stage_sha=sha(p/"verified.json"),
         user_input=path,review=sha(R/path),code=sha(Path(__file__)),
         original=sha(Path(__file__).with_name("history_review.py")),rules=sha(R/"错题引用判读.md"),
         files={f.name:sha(f) for f in dest.iterdir()}))


if __name__=="__main__":
    cmd,tag,src,*args=sys.argv[1:]
    if cmd=="stage":
        stage(tag,src,args)
    elif cmd=="rate":
        finalize(tag,src,*args)
    else:
        raise ValueError(cmd)
