"""Exact E student-token replay panel. No regenerated or re-tokenized student prefixes."""
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
from collections import Counter

PARENT="8618589cd03e00b78522101ced1e9109430f35f98a5468ce6e16e5a60da95246"
PANEL="7b9832c614dca37e52519b914865974754be16ca27dcfaeed5fa2def832ddea2"
BIND="b530e59e54a695859966d10d5d8e4e7d54e6e7c09e5d113721a07b7d42032504"
VERIFIED="6f622bc8da18b809c38667498f9faff2ac9f636fe53ee70ec89ef8aae1d250c6"
ROLLOUT="1d7a592a597025181685fab4a6b0a84a8719dafc0735dd52978655aa8f939812"
INITIAL="ae38c2db91ce7db8cde62c5d0c1aed9e5f1fc2cb8a8f25ed932ab5fddb2aa3e6"
BASE="a09a35458c702b33eeacc393d103063234e8bc28"
PIN="019c6ba25a77cd8ef587990201815cea31ac1fb3b9a373b13068d0a76ef164d7"
ARMS="BCDE"
LABELS=(32664,28726)
PAT=re.compile("[做答算][对错]")
EOS={151645,151643}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()


def bind(record):
    return hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def rows(path):
    return [json.loads(x) for x in Path(path).read_bytes().splitlines()]


def write(path,data):
    with path.open("x",encoding="utf8") as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=1)


def save(path,records):
    with path.open("x",encoding="utf8",newline="\n") as f:
        for row in records:
            print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=f)


def tabulate(path,records):
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def select(tokens,text,decode):
    """Find exact original token boundaries. Textual matches inside merged tokens are ineligible."""
    assert tokens and decode(tokens)==text
    textual={m.end()-1:m[0] for m in PAT.finditer(text)}
    hits=[]
    for j,z in enumerate(tokens):
        if j==0 or z not in LABELS:
            continue
        before=decode(tokens[:j])
        label="对错"[LABELS.index(z)]
        if not before.endswith(("做","答","算")):
            continue
        assert decode([z])==label and decode(tokens[:j+1])==before+label
        assert text.startswith(before+label) and textual[len(before)]==before[-1]+label
        hits.append(dict(pos=j,char_pos=len(before),phrase=before[-1]+label,token=z))
    covered={x["char_pos"] for x in hits}
    excluded=[dict(char_pos=p,phrase=w) for p,w in textual.items() if p not in covered]
    assert len(hits)+len(excluded)==len(textual)
    k=hits[0]["pos"] if hits else 0
    return dict(hit=bool(hits),pos=k if hits else None,read_pos=k,phrase=hits[0]["phrase"] if hits else "",
                prefix=decode(tokens[:k]),target=tokens[k],hits=hits,excluded=excluded,
                samples_sha=bind(tokens),prefix_sha=bind(tokens[:k]),n=len(tokens))


def panel(root):
    from ..tutor_evolve20.lesson import engine,encode,prompt
    d=root/"E_full01_gpu"
    p=d/"payload"
    material=root/"materials03"
    assert __debug__ and sha(p/"bind.json")==BIND and sha(d/"verified.json")==VERIFIED
    cfg=read(p/"bind.json")
    ok=read(d/"verified.json")
    assert read(root/"E_full01/verified.json")==ok
    assert cfg["arm"]==ok["arm"]=="E" and not cfg["short"] and not ok["short"]
    assert cfg["parent"]==ok["parent"]==PARENT and ok["init"]==INITIAL
    assert cfg["sampler"]=="default" and cfg["kl_position"]=="uniform" and cfg["batch"]==4
    assert cfg["fit"]==sha(material/"fit.jsonl")==PANEL and cfg["plan"]==sha(material/"manifest.json")
    assert all(sha(p/k)==v for k,v in cfg["sha"].items())
    assert all(sha(d/"result"/k)==v for k,v in ok["artifacts"].items())
    assert ok["artifacts"]["rollouts.jsonl"]==ROLLOUT
    assert ok["teacher_unchanged"] and ok["steps"]==32 and ok["fit"]==128
    assert [encode(t) for t in "对错"]==[[LABELS[0]],[LABELS[1]]]
    decode=lambda s:engine().decode(s,skip_special_tokens=True)
    orig=rows(d/"result/rollouts.jsonl")
    full=rows(material/"fit.jsonl")
    limited=rows(p/"fit.jsonl")
    assert len(orig)==len(set(x["id"] for x in orig))==128
    assert [x["id"] for x in full]==read(root.parent/"pedagogical_planning/structure128_20261220_r1/data01/panel.json")["fit"]
    records=[]
    for i,(x,r,y) in enumerate(zip(full,orig,limited,strict=True),1):
        assert x["id"]==r["id"]==y["id"] and r["i"]==i-1
        assert set(x["teachers"])==set(ARMS) and x["teachers"]["B"]==x["public"]==y["public"]
        assert x["teachers"]["E"]==y["teachers"]["E"]
        assert all(t[0]==x["public"][0] and t[1]["content"].startswith(x["public"][1]["content"])
                   for t in x["teachers"].values())
        prompts={a:prompt(x["teachers"][a]) for a in ARMS}
        assert prompts["B"]==r["prompt"] and prompts["E"]==r["teacher"]
        assert r["student_offset"]==len(prompts["B"])-1 and r["teacher_offset"]==len(prompts["E"])-1
        assert r["gold"]==x["full"]==y["full"] and r["keep"]==[1]*len(x["full"])
        assert r["input_shift_verified"] and r["kl_weight"]==r["ce_weight"]==.5
        s=r["tokens"]
        assert r["sampler"]=="default" and r["kl_range"]==[0,len(s)] and len(r["kl_gradient"])==len(s)
        assert 0<len(s)<=384 and s[-1] in EOS and not EOS.intersection(s[:-1])
        assert all(len(ps)+len(s)<=32768 for ps in prompts.values())
        selected=select(s,r["response"],decode)
        k=selected["read_pos"]
        records.append(dict(i=i,id=r["id"],step=1+(i-1)//4,**selected,tokens=s,
             original=r["response"],observed_E_grad_norm=r["kl_gradient"][k],
             noncanonical_response=encode(r["response"])!=s[:-1],
             noncanonical_prefix=encode(selected["prefix"])!=s[:k],
             offsets={a:len(ps)-1+k for a,ps in prompts.items()},
             prompts=prompts,position_scale=.5/(4*len(s))))
    assert sum(x["n"] for x in records)==ok["kl_tokens"]
    return records,full


def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    data,full=panel(out.parent)
    save(out/"panel.jsonl",data)
    blind=[]
    for row,x in zip(data,full,strict=True):
        blind.append({k:row[k] for k in ("i","id","step","hit","pos","read_pos","target","n","phrase",
            "noncanonical_response","noncanonical_prefix","prefix","original")}|{"public":x["public"][1]["content"]})
    tabulate(out/"events.csv",blind)
    summary=dict(n=len(data),hits=sum(t["hit"] for t in data),all_token_hits=sum(len(t["hits"]) for t in data),
        no_hit=sum(not t["hit"] for t in data),excluded=sum(len(t["excluded"]) for t in data),
        noncanonical_response=sum(t["noncanonical_response"] for t in data),
        reencoded_prefix_diff=[t["i"] for t in data if t["noncanonical_prefix"]],
        phrases=Counter(t["phrase"] for t in data if t["hit"]),kl_tokens=sum(t["n"] for t in data),
        parent=PARENT,verified=VERIFIED,materials=PANEL,rollout=ROLLOUT,source=sha(Path(__file__)),
        panel=sha(out/"panel.jsonl"),blind=sha(out/"events.csv"),api=0,gpu=0)
    write(out/"verified.json",summary)
    print(summary)


if __name__=="__main__":
    prepare(Path(sys.argv[1]))
