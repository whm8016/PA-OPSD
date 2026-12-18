"""Deployment fidelity and same-prefix paired estimates for the two-view experiment."""
import json
import sys
from pathlib import Path

from .effects import ALIGN, BASE, TOK, Tokenizer, citation, dev, estimate, fields, load, read, sha, write
from .tree import probability

ARMS = ("repeat", "swap")


def verify_free(p, d, mode, receipt):
    tok = Tokenizer.from_file(str(TOK))
    n = 4 if mode == "smoke" else 140
    cards = read(ALIGN / "panel01/inputs/dev.jsonl")
    assert len(cards) == 140
    for name in ARMS:
        src = d / (name + ".jsonl")
        assert sha(src) == receipt["reverse"][name]
        rows = read(src)
        assert len(rows) == n
        actual = read(p / name / "generate/responses.jsonl")
        if n == 140:
            assert rows[:4] == read(p / "tree_smoke" / (name + ".jsonl"))
        for c, z, o in zip(cards[:n], rows, actual[:n], strict=True):
            assert z["id"] == o["id"] == c["id"] and z["prediction"] == o["prediction"] == c["prediction"]
            system, user = c["public"]
            head, body, end = fields(user["content"])
            before = tok.decode(z["prompt"], skip_special_tokens=False)
            prefix = "<|im_start|>system\n" + system["content"] + "<|im_end|>\n<|im_start|>user\n"
            suffix = "<|im_end|>\n<|im_start|>assistant\n"
            assert before.startswith(prefix) and before.endswith(suffix)
            a, b, last = fields(before[len(prefix):-len(suffix)])
            expected = dict(body, 可引用历史=body["可引用历史"][::-1])
            assert (a, b, last) == (head, expected, end)
            assert tok.encode(before, add_special_tokens=False).ids == z["prompt"]
            assert tok.decode(z["tokens"]) == z["content"] and len(z["tokens"]) <= 192


def summary(rows, keys):
    result = {"n":len(rows)}
    for name in ARMS:
        result[name]={k:sum(r[name][k] for r in rows)/len(rows) for k in keys}
    result["swap-repeat"] = {
        k:estimate([float(r["swap"][k])-float(r["repeat"][k]) for r in rows],[r["q"] for r in rows])
        for k in keys
    }
    return result


def original(p,out):
    assert load(p/"matched02/summary.json")["mode"]=="formal"
    dirs={"uniform":BASE,**{a:p/a for a in ARMS}}
    rows=dev(p,dirs)
    write(out/"by_student.jsonl",rows)
    report={}
    for tag,group in (("all",rows),("fixed",[r for r in rows if r["fixed"]])):
        result=summary(group,["only","wrong","none","outside","cap","empty","chars","gate","same"])
        result["counts"]={a:{k:sum(r[a][k] for r in group) for k in result[a] if k!="chars"} for a in ARMS}
        report[tag]=result
        print(tag,result["counts"],result["swap-repeat"]["only"])
    report["source"]={a:sha(f/"generate/responses.jsonl") for a,f in dirs.items()}
    return report


def readout(p,out):
    d=p/"tree_full"
    verify_free(p,d,"full",load(d/"receipt.json"))
    f=d/"measurements.jsonl"
    assert sha(f)==load(d/"verified.json")["sha"]
    logs={(r["arm"],r["index"]):r["logs"] for r in read(f)}
    assert len(logs)==190
    keys=read(p/"tree01/key.jsonl")
    assert len(keys)==95
    measured=[]
    for i,t in enumerate(keys):
        row=dict(i=t["i"],q=t["qid"])
        for arm in ARMS:
            a,b=[probability(t["tails"],ls) for ls in logs[arm,i]]
            o,r=a["success"],b["success"]
            row[arm]=dict(worst=min(o,r),original=o,reverse=r,average=(o+r)/2,distance=abs(o-r),
                gap_original=a["gap"],gap_reverse=b["gap"],gap_average=(a["gap"]+b["gap"])/2,
                wrong_original=a["wrong"],wrong_reverse=b["wrong"])
        measured.append(row)
    write(out/"probabilities.jsonl",measured)
    report={"fixed":summary(measured,list(row["swap"])),"measurements":sha(f)}
    print("primary",report["fixed"]["swap-repeat"]["worst"])
    group={r["id"] for r in read(ALIGN/"uniform_full/grid.jsonl")}
    assert len(group)==110
    orig=read(p/"generated01/by_student.jsonl")
    files=load(p/"generated01/summary.json")["source"]
    reverse={a:read(d/(a+".jsonl")) for a in ARMS}
    for a in ARMS:
        assert files[a]==sha(p/a/"generate/responses.jsonl")
    results=[]
    for i,(card,r) in enumerate(zip(read(ALIGN/"panel01/inputs/dev.jsonl"),orig,strict=True)):
        h,body,_=fields(card["public"][1]["content"])
        q=h.splitlines()[1][1:-1]
        assert q==r["q"] and card["id"]==r["id"] and r["i"]==i+1
        records=body["可引用历史"]
        visible={z.splitlines()[0][1:-1] for z in records}-{q}
        good={z.splitlines()[0][1:-1] for z in records if z.endswith("结果: 正确")}-{q}
        mixed=bool(good and visible-good)
        assert mixed==(r["id"] in group)
        row=dict(i=i+1,q=q,mixed=mixed)
        for a in ARMS:
            x=reverse[a][i]
            assert x["id"]==r["id"]
            z=citation(x["content"],q,good,visible)
            o=r[a]["only"]
            row[a]=dict(both=o and z["only"],original=o,reverse=z["only"],wrong_rev=z["wrong"],
                none_rev=z["none"],outside_rev=z["outside"],cap_rev=len(x["tokens"])==192,
                empty_rev=not x["content"].strip(),reverse_citations=z["cited"])
        results.append(row)
    write(out/"free.jsonl",results)
    for k,sub in (("free",results),("mixed",[x for x in results if x["mixed"]])):
        report[k]=summary(sub,[q for q in row["swap"] if q!="reverse_citations"])
        print(k,report[k]["swap-repeat"]["both"])
    return report


if __name__=="__main__":
    mode,p,out=sys.argv[1:]
    out=Path(out)
    out.mkdir()
    result={"original":original,"readout":readout}[mode](Path(p),out)
    result["code"]=sha(Path(__file__))
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),"utf8")
