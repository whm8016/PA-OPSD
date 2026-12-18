"""Exploratory within-student evidence comparison, existing official grades only."""
import sys, json, re
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from ..evidence_choice.compare import (
    collect, paired, contrast, PACK, ARC, bind, read, load, write, sha, ROOT, mentioned
)
from ..evidence_choice.controls import fit
from .trace import TOK, Tokenizer, digits, locate


def match_groups(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["i"], r[key])].append(r)
    by_person = defaultdict(list)
    for group in groups.values():
        for t in contrast(group, "all"):
            by_person[t["i"]].append(t)
    return [dict(i=i, qid=g[0]["qid"], strata=len(g),
                 limits=np.mean([u["limits"] for u in g], axis=0).tolist())
            for i, g in sorted(by_person.items())]


def run(trace, out):
    assert __debug__
    out.mkdir()
    public = read(PACK/"public.jsonl")
    _, info = bind(public, load(PACK/"manifest.json"))
    data = collect(public, info["protocol"])
    pool = read(trace/"dev42.jsonl")
    prev = ROOT/"evidence_choice_20261216_r1/compare01"
    assert sha(ARC/"summary.json") == load(prev/"summary.json")["archive"]
    refs = read(prev/"paired.jsonl")
    tok = Tokenizer.from_file(str(TOK))
    table = digits(lambda t: tok.encode(t, add_special_tokens=False).ids)
    sources = {arm: read(ROOT/v["source"]) for arm,v in load(ARC/"summary.json")["sources"].items()}
    count = Counter()
    unique = {}
    for r in data:
        j = r["i"]-1
        z = sources[r["arm"]][j]
        b, ref = pool[j], refs[j]
        assert z["id"] == ref["id"] == r["id"] and ref["qid"] == b["q"]
        seq = z["tokens"]
        assert tok.decode(seq) == r["text"]
        d = locate(seq, tok.decode, table, b["choices"])
        if not d:
            continue
        count["active"] += 1
        m = re.match(r"\[(\d+)\]", r["text"][r["text"].index("["):])
        if not m or m[1] not in b["choices"]:
            continue
        count["eligible"] += 1
        old = m[1]
        prefix = tok.decode(seq[:d["k"]])
        assert prefix == d["lexical"] + d["prefix"]
        k = r["id"], r["text"]
        if k not in unique or (not unique[k]["score"] and r["score"]):
            unique[k] = dict(**r, qid=b["q"], match=bool(b["choices"][old]), first=old,
                prefix=prefix, single=len(mentioned(r["text"])-{b["q"]})==1,
                reference=old in ref["ref"], template=r["text"].replace("["+old+"]","[#]"))
    rows = list(unique.values())
    write(out/"rows.jsonl",rows)
    result = dict(raw=len(data), **count, distinct=len(rows), graded=sum(bool(t["score"]) for t in rows),
        sources=sha(ARC/"summary.json"), plan=sha(out.parent/"关联预案.md"), code=sha(Path(__file__)),
        records=sha(trace/"dev42.jsonl"), references=sha(prev/"paired.jsonl"))
    for k in ("all","single","no_cap","complete","prefix","reference","template"):
        if k in ("prefix","reference","template"):
            pairs = match_groups(rows,k)
        else:
            pairs = contrast([r for r in rows if k!="single" or r["single"]],k)
        write(out/(k+".jsonl"),pairs)
        result[k] = paired(pairs)
        if pairs:
            result[k]["directions"] = dict(Counter(
                "up" if a[0][2]>1e-8 else "down" if a[1][2]<-1e-8 else "tie" if abs(a[1][2]-a[0][2])<1e-8 else "uncertain"
                for a in [x["limits"] for x in pairs]))
        print(k, result[k])
    who = {t["i"] for t in read(out/"complete.jsonl")}
    result["adjusted"] = fit([t for t in rows if t["i"] in who and t["score"]], True) if who else None
    print("adjusted", result["adjusted"])
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),"utf8")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
