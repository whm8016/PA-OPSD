"""Build immutable same-prefix views. Aggregate success probabilities offline."""
import json
import math
import sys
from pathlib import Path
from .trace import TOK, Tokenizer, BASE, ALIGN, fields, read, sha, write, load, digits, locate


def nodes(tails):
    return sorted({t[:j] for t in tails for j in range(len(t)+1)}, key=lambda s: (len(s),s))


def build(root, out):
    assert __debug__
    out.mkdir()
    legacy = root.parent/"citation_prefix_20261216_r1/trace02"
    guard = root/"guard01"
    frozen = load(guard/"summary.json")
    assert frozen["source"]==sha(legacy/"summary.json") and frozen["entry"]==sha(Path(__file__).with_name("run.py"))
    src = BASE/"generate/responses.jsonl"
    assert sha(src)==load(BASE/"verified.json")["sha256"]==load(legacy/"summary.json")["dev"]["42"]["sha"]
    public=ALIGN/"panel01/inputs/dev.jsonl"
    tok=Tokenizer.from_file(str(TOK))
    enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    table=digits(enc)
    vocab=tok.get_vocab()
    assert {t for t in vocab if t and t[0] in table}==set(table)
    closers=sorted(v for t,v in vocab.items() if t.startswith("]"))
    assert len(closers)==211 and all(tok.decode([v]).startswith("]") for v in closers)
    req=[]
    keys=[]
    for i,(z,a,g,card) in enumerate(zip(read(src),read(legacy/"dev42.jsonl"),read(guard/"dev42.jsonl"),read(public),strict=True),1):
        assert i==a["i"]==g["i"] and z["id"]==card["id"]==g["id"]
        d=g["decision"]
        if not d:
            continue
        assert d==locate(z["tokens"], tok.decode,table,a["choices"])==a["decision"]
        start=d["prefix"]
        written=z["tokens"][:d["k"]]
        assert tok.decode(written)==d["lexical"]+start
        c={q[len(start):]:v for q,v in a["choices"].items() if q.startswith(start)}
        assert "" not in c and set(c.values())=={0,1}
        pos={k[0] for k,v in c.items() if v}
        neg={k[0] for k in c}-pos
        assert sorted(table[x] for x in pos)==d["pos"] and sorted(table[x] for x in neg)==d["neg"]
        system,user=card["public"]
        head,body,end=fields(user["content"])
        records=body["可引用历史"]
        assert {r.splitlines()[0][1:-1] for r in records if r.endswith("结果: 正确")}-{a["q"]}=={q for q,v in a["choices"].items() if v}
        views=[]
        for reverse in [False,True]:
            history=dict(body,可引用历史=records[::-1] if reverse else records)
            txt=head+"学情记录\n"+json.dumps(history,ensure_ascii=False)+"\n预测诊断："+end
            p=enc("".join("<|im_start|>"+m["role"]+"\n"+m["content"]+"<|im_end|>\n" for m in [system,dict(user,content=txt)])+"<|im_start|>assistant\n")
            if not reverse:
                assert z["prompt"]==p and txt==user["content"]
            else:
                assert p!=z["prompt"] and fields(txt)[1]["可引用历史"][::-1]==records
            views.append(p+written)
        req.append(dict(index=len(req), views=views, nodes=[[table[v] for v in t] for t in nodes(c)]))
        keys.append(dict(i=i,qid=a["q"],tails=c,prefix=start,shared=any(t[0] in pos and not y for t,y in c.items())))
    assert len(keys)==95 and len({b["qid"] for b in keys})==66 and sum(b["shared"] for b in keys)==16
    write(out/"inputs.jsonl",req)
    write(out/"key.jsonl",keys)
    (out/"alphabet.json").write_text(json.dumps(dict(digits=[table[str(t)] for t in range(10)],closers=closers)),"utf8")
    files=[root/"同前文读出.md",src,public,legacy/"dev42.jsonl",guard/"dev42.jsonl",TOK,Path(__file__),out/"inputs.jsonl",out/"key.jsonl",out/"alphabet.json"]
    summary=dict(students=len(keys),nodes=sum(len(v["nodes"]) for v in req),checks={str(v.resolve()):sha(v) for v in files})
    (out/"binding.json").write_text(json.dumps(summary,indent=2),"utf8")
    print("students, unique nodes per model per order",len(req),summary["nodes"])


def probability(tails, logs):
    """Sum disjoint digit-path + right-bracket events under a single fixed context."""
    table=dict(zip(nodes(tails),logs,strict=True))
    for vec in logs:
        assert len(vec)==11 and all(math.isfinite(v) and v<=1e-6 for v in vec)
        assert sum(math.exp(x) for x in vec)<=1.00001
    full={}
    for t in tails:
        full[t]=math.exp(sum(table[t[:j]][int(ch)] for j,ch in enumerate(t))+table[t][10])
    pos={t[0] for t,v in tails.items() if v}
    neg={t[0] for t in tails}-pos
    mass=lambda chars:math.fsum(math.exp(table[""][int(ch)]) for ch in sorted(chars))
    plus,minus=mass(pos),mass(neg)
    success=sum(full[t] for t in tails if tails[t])
    wrong=sum(full.values())-success
    assert plus>0 and minus>0 and success<=plus+1e-5 and success+wrong<=plus+minus+1e-5
    shared_wrong=sum(full[t] for t in tails if not tails[t] and t[0] in pos)
    return dict(success=success,wrong=wrong,valid=success+wrong,positive_digit=plus,negative_digit=minus,
                gap=math.log(plus)-math.log(minus),lost=plus-success,shared_wrong=shared_wrong,
                drift=plus-success-shared_wrong)


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
