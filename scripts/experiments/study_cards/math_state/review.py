"""Score all fixed new templates against a pre-written single-reader key."""
from .common import data, dump, lines, checked, BASE

def run(out,inventory,freeze):
    lock=data.read_json(checked(freeze,"lock.json"))
    assert data.digest(checked(inventory,"review.jsonl"))==lock["review"]
    for module,digest in lock["codes"].items():assert data.digest(out/"code"/(module+".py"))==digest
    rows=data.read_jsonl(checked(inventory,"review.jsonl"))
    fields={r["q"]:r for r in data.read_jsonl(checked(freeze,"fields.jsonl"))}
    source=BASE/"审题60.tsv"
    labels=source.read_text(encoding="utf8").splitlines()
    per=[]
    for x,label in zip(rows,labels,strict=True):
        q,r,b,g,why=label.split(maxsplit=4)
        assert q==x["q"]
        y=fields[q]
        got={"ratio":{"none":"-","plain":"P","plus":"+","minus":"M","multiple":"X","unknown":"?"}[y["ratio"]],
             "flow":{"none":"-","transfer":"T","mixed":"B","out":"O","in":"I","unknown":"?"}[y["flow"]],
             "target":{"pair":"P","total":"S","before":"B","after":"A","single":"Q","other":"Z"}[y["target"]]}
        expected=dict(ratio=r,flow=b,target=g)
        ok={k:got[k]==v for k,v in expected.items() if k!="target" or g!="-"}
        per.append(dict(**x,expected=expected,reason=why,obtained=got,evidence=y["evidence"],ok=ok,pass_all=all(ok.values())))
    lines(out/"paired.jsonl",per)
    counts={}
    for key in ["ratio","flow","target"]:
        subset=[z for z in per if key in z["ok"]]
        active=[z for z in subset if z["expected"][key]!="-"]
        counts[key]=dict(n=len(subset),correct=sum(z["ok"][key] for z in subset),positive=len(active),
            positive_correct=sum(z["ok"][key] for z in active),
            false_positive=sum(z["expected"][key]=="-" and z["obtained"][key] not in ("-","?") for z in subset),
            abstain=sum(z["obtained"][key]=="?" for z in subset),
            errors=[z["q"] for z in subset if not z["ok"][key]])
    counts["all"]=dict(n=len(per),pass_all=sum(z["pass_all"] for z in per),active=sum("target" in z["ok"] for z in per),
                       active_pass=sum(z["pass_all"] for z in per if "target" in z["ok"]),
                       image=sum("[图]" in z["body"] for z in per))
    print(counts)
    dump(out/"results.json",dict(counts=counts,reader="Codex single review",labels=data.digest(source),
        rubric=data.digest(BASE/"审题口径.md"),lock=lock))
