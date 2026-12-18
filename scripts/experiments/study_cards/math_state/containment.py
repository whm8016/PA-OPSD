"""Post-reading sensitivity. Flag near-containment as well as Jaccard duplicates."""
import re
from .common import BASE, KNOWN, checked, data, dump, lines
from .second import change


def grams(body):
    x = re.sub(r"\d+(?:\.\d+)?","#",body)
    return {x[j:j+3] for j in range(len(x)-2)}


def match(a,b):
    n = len(a & b)
    if n>=12 and n >= .8*min(len(a),len(b)):
        return dict(intersection=n,containment=n/min(len(a),len(b)),jaccard=n/len(a|b))


def run(out, inventory, freeze, origin, stage, source=None, score=None):
    assert stage in ("identify","check")
    if stage=="identify":
        earlier = set(KNOWN)
        for folder,name in ((inventory,"review.jsonl"), (freeze,"audit_only_certificates.jsonl")):
            earlier.update(x["q"] for x in data.read_jsonl(checked(folder,name)))
        bodies = {x["q"]:grams(x["body"]) for x in data.read_jsonl(checked(inventory,"items.jsonl"))}
        rows = data.read_jsonl(checked(origin,"review.jsonl"))
        active = sorted(earlier)
        records = []
        for r in rows:
            q = r["q"]
            hits = [dict(q=s,source="prior" if s in earlier else "within",**v)
                    for s in active if (v:=match(bodies[q],bodies[s]))]
            records.append(dict(q=q,exclude=bool(hits),hits=hits))
            if not hits:
                active.append(q)
        assert "5099" in [s["q"] for v in records if v["q"]=="6801" for s in v["hits"]]
        lines(out/"marked.jsonl",records)
        dump(out/"settings.json",dict(code=data.digest(out/"code"/"containment.py"),
              labels=data.digest(BASE/"审题100.tsv"),rule=data.digest(BASE/"近重复补充.md")))
        print([r["q"] for r in records if r["exclude"]])
        return
    info = data.read_json(checked(source,"settings.json"))
    assert info["code"] == data.digest(out/"code"/"containment.py")
    assert info["labels"] == data.read_json(checked(score,"results.json"))["key"]
    marks = data.read_jsonl(checked(source,"marked.jsonl"))
    rows = data.read_jsonl(checked(score,"paired.jsonl"))
    assert [r["q"] for r in rows] == [r["q"] for r in marks]
    keep = [r for r,m in zip(rows, marks, strict=True) if not m["exclude"]]
    lines(out/"sensitivity.jsonl",keep)
    result = {}
    for group,subset in (("all",keep),("positive",[r for r in keep if r["expected"]["target"]!="-"])):
        result[group] = change(*[[z["judged"][k]["joint"] for z in subset] for k in ("extension","baseline")])
    dump(out/"results.json",result)
    print(result)
