"""Select verbatim replies before joining any dev labels or evaluations."""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer

from ..citation_alias.prepare import TOK
from ..harness.learn import fit_choice, matrix, mentioned
from ..lesson_rank.pack import ROOT, OLD, FOLDERS, NAMES, read, load, sha, write, extract, fields

POOL = ROOT/"harness_public_20261216_r1/public.jsonl"
WEIGHTS = ROOT/"harness_choice_20261216_r1/ranker.json"
PACK = ROOT/"lesson_rank_20261216_r1/pack01"
RAW = ROOT/"gold_evidence_first/inputs_v1"
BASE = "uniform"
ORDER = ("joint314", "repair", "paired", "sft420", "sft314")


def choose(top, probability, correct, cited, cap, nonempty):
    """No references, judge, response reasons, or scores."""
    eligible = {a for a in ORDER if nonempty[a] and not cap[a]}
    backed = {a for a in eligible if len(cited[a]) == 1 and cited[a] <= correct}
    matches = {a for a in backed if cited[a] == {top}}
    def first(options):
        return next((a for a in ORDER if a in options), BASE)
    change = top in correct and top not in cited[BASE]
    gate = change and probability >= 0.5
    return dict(original=BASE, main=first(matches) if gate else BASE,
                no_threshold=first(matches) if change else BASE,
                any_success=first(backed) if not (cited[BASE] and cited[BASE]<=correct) else BASE,
                completion=first(eligible) if cap[BASE] else BASE,
                two=first({"joint314"} & matches) if gate else BASE)


def pools():
    assert sha(POOL) == '6cf15519ca0444b69b71a687ac8d2d723ee07bebfea4a54ca8bf983eb43093b5'
    with POOL.open(encoding="utf8") as f:
        return [json.loads(l) for i,l in enumerate(f) if i<420 or i>=560]


def train(rows):
    assert sha(WEIGHTS)=="d2d22eff2562257156529a81a13fa8fc8032d8360892388bd7f8f9a67ab0b99e"
    src=read(RAW/"sft_memory_first.jsonl")
    assert [t["sample_id"] for t in src]==[r["id"] for r in rows]
    ref=[json.loads(t["messages"][-1]["content"]) for t in src]
    with threadpool_limits(1):
        model=fit_choice(rows,ref,"content")
    original=load(WEIGHTS)["content"]
    err=max(abs(x-y) for x,y in zip(model["w"],original["w"],strict=True))
    print("train",model["n"],"difference",err)
    assert err<1e-5 and model["n"]==original["n"]==242
    return original,err


def rank(r,w):
    if not r["pool"]:
        return None,0.,False
    scores=softmax(matrix(r)@w)
    j=int(scores.argmax())
    item=r["pool"][j]
    return item["q"],float(scores[j]),bool(item["unique"] and item["x"][4])


def run(out):
    assert __debug__
    out.mkdir()
    data=pools()
    fit,dev=data[:420],data[420:]
    assert len(dev)==140
    for key in [lambda x:x["id"].split("||")[0], lambda x:x["qid"]]:
        assert not set(map(key,fit)) & set(map(key,dev))
    model,err=train(fit)
    public=PACK/"public.jsonl"
    assert sha(public)==load(PACK/"manifest.json")["dev"]
    rows=read(public)
    byid={r["id"]:r for r in dev}
    assert len(byid)==len(rows)==140
    tok=Tokenizer.from_file(str(TOK))
    sources={}
    records={}
    for d in FOLDERS:
        path=d/"generate/responses.jsonl"
        assert sha(path)==load(d/"verified.json")["sha256"]
        sources[str(path)]=sha(path)
        records[d.name]=read(path)
        assert len(records[d.name])==140
    results=[]
    for i,t in enumerate(rows):
        r=byid[t["id"]]
        q=extract(t["public"])[0]
        assert r["qid"]==q
        _,card,_=fields(t["public"][1]["content"])
        good={h.splitlines()[0][1:-1] for h in card["可引用历史"] if h.endswith("结果: 正确")}-{q}
        name,p,valid=rank(r,model["w"])
        prompt=tok.encode("".join("<|im_start|>"+m["role"]+"\n"+m["content"]+"<|im_end|>\n" for m in t["public"])+"<|im_start|>assistant\n",add_special_tokens=False).ids
        cited,cap,body={},{},{}
        for a,text in zip(NAMES,t["texts"],strict=True):
            z=records[a][i]
            assert z["id"]==t["id"] and z["content"]==text and z["prompt"]==prompt
            assert len(z["tokens"])<=192
            body[a]=text
            cited[a]=mentioned(text)-{q}
            cap[a]=len(z["tokens"])==192
        choices=choose(name if valid else None,p,good,cited,cap,{k:bool(v.strip()) for k,v in body.items()})
        results.append(dict(i=i+1,id=t["id"],qid=q,top=name,prob=p,valid=valid,good=sorted(good),
            cap=cap,cited={a:sorted(v) for a,v in cited.items()},choices=choices,content=body[choices["main"]]))
    write(out/"selection.jsonl",results)
    n={k:sum(t["choices"][k]!=BASE for t in results) for k in results[0]["choices"]}
    lock=dict(files=sources,model=sha(WEIGHTS),error=err,training=420,pool=sha(POOL),
        code=sha(Path(__file__)),selection=sha(out/"selection.jsonl"),plan=sha(out.parent/"预案.md"),changed=n)
    (out/"lock.json").write_text(json.dumps(lock,indent=2),"utf8")
    print(n)


if __name__=="__main__":
    run(Path(sys.argv[1]))
