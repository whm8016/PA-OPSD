"""Compare actual CE and online KL prefix support. Read training logs only."""
import re
import json
import sys
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
from ..grounded_opd.panel import target_mask, SENTENCE, BRACKET
from ..lesson_rank.pack import ROOT, OLD, read, sha, write, extract, fields
from ..citation_alias.prepare import TOK
from ..harness.features import fields as parse
from ..classifier_content import unpack

BASE=OLD/"uniform"
ROUTE=OLD/"route"
MATH=ROOT/"next_step_20261216_r1/math"
RAW=ROOT/"gold_evidence_first/inputs_v1/sft_memory_first.jsonl"


def intersection(r,k):
    return k<len(r["tokens"]) and r["gold"][:k]==r["tokens"][:k]


def run(out):
    assert __debug__
    out.mkdir()
    tok=Tokenizer.from_file(str(TOK))
    inputs=OLD/"panel01/train.jsonl"
    raw={r["sample_id"]:r for r in read(RAW)}
    rows=read(inputs)
    assert len(raw)==len(rows)==420
    logs={}
    hashes={str(p):sha(p) for p in (RAW,inputs,TOK)}
    for d in (BASE,ROUTE,MATH):
        path=d/"rollouts.jsonl"
        hashes[str(path)]=sha(path)
        logs[d.name]=read(path)
        assert [t["id"] for t in logs[d.name]]==[t["id"] for t in rows]
    def ids(msg):
        return tok.encode("".join("<|im_start|>"+t["role"]+"\n"+t["content"]+"<|im_end|>\n" for t in msg)+"<|im_start|>assistant\n",add_special_tokens=False).ids
    hits=[]
    cases=[]
    for i,x in enumerate(rows):
        data=raw[x["id"]]
        qid,_=extract(x["public"])
        q,h=unpack(data)
        assert len(h)==199 and parse(q)["qid"]==qid
        time=parse(q)["date"]
        card=fields(x["public"][1]["content"])[1]["可引用历史"]
        assert all(v in h and parse(v)["date"]<time for v in card)
        hist=list(map(parse,h))
        text=x["content"]
        assert text==json.loads(data["messages"][-1]["content"])["content"]
        y=tok.encode(text,add_special_tokens=False)
        mask=target_mask(y.offsets,x["spans"])
        pp=ids(x["public"])
        tp=ids(x["teacher"])
        for name,group in logs.items():
            r=group[i]
            assert r["prompt"]==pp and r["teacher"]==tp
            assert r["gold"]==y.ids+[151645] and r["keep"]==mask
            assert len(r["ce_gradient"])==len(mask) and len(r["kl_gradient"])==len(r["tokens"])
            if name=="route":
                assert all(k or v==0 for k,v in zip(mask,r["ce_gradient"],strict=True))
        demo=x["teacher"][1]["content"].split("教学示范中可参考的片段（仅供备课）\n")[1].split("\n请按给定学情")[0]
        assert demo=="\n".join(m.group() for m in SENTENCE.finditer(text) if list(m.span()) not in x["spans"])
        bad=[]
        for match in BRACKET.finditer(text):
            old=match.group(1)
            if old==qid:continue
            state="good" if old in x["good"] else "wrong" if old in x["visible"] else "off"
            prior=[z["result"] for z in hist if z["date"]<time and z["qid"]==old]
            status="mixed" if len(set(prior))>1 else prior[0] if prior else "absent"
            positions=[j for j,(a,b) in enumerate(y.offsets) if b>match.start(1) and a<match.end(1)]
            assert positions and "".join(tok.decode([y.ids[j]]) for j in positions)==old
            item=dict(i=i+1,qid=qid,old=old,state=state,prior=status,prior_n=len(prior),ix=positions,masked=sum(not mask[j] for j in positions))
            if state!="good":
                assert item["masked"]==len(positions)
                bad.extend(positions)
            for name,group in logs.items():
                r=group[i]
                ce=[r["ce_gradient"][k] for k in positions]
                kl=[r["kl_gradient"][k] if intersection(r,k) else None for k in positions]
                item[name]=dict(ce=ce,kl=kl,covered=sum(v is not None for v in kl),first=kl[0] is not None,
                    direct=sum(v>0 for v in ce),strict=sum(a>0 and a>(b or 0.) for a,b in zip(ce,kl)))
            hits.append(item)
        t=logs["route"][i]
        after=[] if not bad else [k for k in range(min(bad)+1,len(mask)-1) if mask[k] and t["ce_gradient"][k]>0]
        cases.append(dict(i=i+1,qid=qid,good=len(x["good"]),bad=len(bad),masked=sum(not k for k in mask),
             kept_after=len(after),after_same=sum(intersection(t,k) for k in after),teacher_head=demo[:75],target_head=text[:75]))
    write(out/"mentions.jsonl",hits)
    write(out/"cases.jsonl",cases)
    counts=dict(n=len(rows),occurrences=len(hits),unsupported=sum(bool(r["bad"]) for r in cases),
        after=sum(bool(r["kept_after"]) for r in cases),supervised_after=sum(r["kept_after"] for r in cases),
        same_after=sum(r["after_same"] for r in cases),masked=sum(r["masked"] for r in cases),
        entry=sha(Path(__file__)),hashes=hashes,issues={})
    for state in ("off","wrong","good","unsupported"):
        items=[r for r in hits if r["state"]==state or (state=="unsupported" and r["state"]!="good")]
        record=dict(n=len(items),people=len({r["i"] for r in items}),prior=dict(Counter(r["prior"] for r in items)),tokens=sum(len(r["ix"]) for r in items))
        for name in logs:
            record[name]={k:sum(r[name][k] for r in items) for k in ("direct","covered","first","strict")}
        counts["issues"][state]=record
        print(state,record)
    print("after",counts["after"],counts["supervised_after"],counts["same_after"])
    (out/"summary.json").write_text(json.dumps(counts,indent=2,ensure_ascii=False),"utf8")


if __name__=="__main__":
    run(Path(sys.argv[1]))
