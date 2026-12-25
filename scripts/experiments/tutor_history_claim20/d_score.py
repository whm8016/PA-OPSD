"""Reconstruct the old 24, remaining 116 and full paired 140 without judge data."""
import hashlib
import hmac
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from .__main__ import DEV, OFFICIAL, PINS, ROOT, SAMPLE, SRC, dump, lines, read, ref, rows, select, sha, stamp
from .d_deal import check, data
from .d_lock import replay
from .hold_lock import SQUARE

LOCK1 = "6aad276f298646bb73f9dabc1bcc6b84abb4ffa7f28a720cc901b2a1e783ab1e"
B, SEED = 20000, 42


def old24(index, arms):
    aux = read(ROOT/f"dmarks{index:02}"/"prior24.json")
    base = ROOT/aux["source"]
    assert sha(base/"verified.json")==aux["verified"]
    log = read(base/"verified.json")
    assert sha(base/"records.jsonl")==log["files"]["records.jsonl"]
    strict = set()
    for part, lock in log["locks"].items():
        p = ROOT/part
        sub = read(p/"sublock.json")
        assert sha(p/"lock.json")==sub["lock"]==lock
        assert sha(p/"subtypes.json")==sub["types"] and sha(p/"frozen.json")==sub["deck"]
        strict.update(read(p/"subtypes.json")["旧题题意或关系冲突"])
    out = {}
    for x in rows(base/"records.jsonl"):
        if x["arm"] not in arms:
            continue
        key, flags = x["key"], x["flags"]
        clean = "".join(k for k in "RWGACP" if k in flags)
        clean += "Q" if key in strict else ""
        clean += "K" if key in aux["K"] else ""
        clean += "J" if key in aux["J"] else ""
        d = bool(set(clean)&set("QRW"))
        clean += "D" if d else ""
        clean += "N" if key in aux["current_only"] or "N" in flags else ""
        assert bool(x["refs"])==("K" not in clean and "N" not in clean)
        out[x["arm"],"24",x["pid"]] = dict(key=key,text=x["text"],flags=clean,
            orig=flags, refs=x["refs"], evidence=x["evidence"], conservative=d,
            deck="prior24", numbers=x["refs"])
    assert len(out)==24*len(arms)
    for k in ["K","J","current_only"]:
        assert set(aux[k])<={x["key"] for x in out.values()}
    return out


def verified(arms, idx, locks):
    blinded = {}
    manifests = []
    maps = {}
    for j, pin in enumerate(locks,1):
        path, marks = ROOT/f"ddeck{j:02}", ROOT/f"dmarks{j:02}"
        assert sha(marks/"lock.json")==pin
        maps[j] = {x["key"]:x for x in replay(path, marks)}
        manifests.append(check(path,True))
    assert len(locks)==idx
    result = old24(idx,arms)
    small = ROOT/"deck01"
    other = ROOT/"ddeck01"
    assert check(small,True)["sample"]==sha(SAMPLE/"frozen.json")
    people = {("24",x["pid"]):x["id"] for x in rows(small/"private/people.jsonl")}
    people.update({("116",x["pid"]):x["id"] for x in rows(other/"people.jsonl")})
    cards = {(s,x["pid"]):x for s,p in [("24",small),("116",other)] for x in rows(p/"cards.jsonl")}
    assert {v for (s,i), v in people.items() if s=="24"} == {x["id"] for x in read(SAMPLE/"panel.json")["selected"]}
    assert len(people)==len({x.split("||")[0] for x in people.values()})==140
    assert sha(OFFICIAL)==PINS[OFFICIAL]
    original = select(OFFICIAL,set(people.values()),"_key")
    dev = select(DEV,set(people.values()))
    source, items = data(arms,people)
    raw = {(a,k):x for a,k,x in items}
    assert source == {a:m for meta in manifests for a,m in meta["arms"].items()}
    assert len(raw)==len(arms)*140
    for j, meta in enumerate(manifests,1):
        p=ROOT/f"ddeck{j:02}"
        assert sha(p/"cards.jsonl")==sha(other/"cards.jsonl")
        assert sha(p/"people.jsonl")==sha(other/"people.jsonl")
        salt=(p/"private/salt").read_bytes()
        order=[]
        for z in rows(p/"blind.jsonl"):
            uid=people["116",z["pid"]]
            order.append(hmac.new(salt,(uid+"\x00"+z["text"]).encode(),hashlib.sha256).hexdigest())
            blinded[j,z["key"]]=z
        assert order==sorted(set(order))
        for z in rows(p/"private/links.jsonl"):
            i=1 if z["prior"] else j
            label=maps[i][z["key"]]
            record=blinded[i,z["key"]]
            assert record["pid"]==label["pid"]==z["pid"]
            assert label["qid"]==cards["116",z["pid"]]["qid"]
            arm=z["arm"]
            assert (arm,"116",z["pid"]) not in result
            result[arm,"116",z["pid"]] = dict(key=z["key"],text=record["text"], flags=label["flags"],
                orig=label["original_flags"], refs=label["refs"], evidence=[label],
                conservative=label["conservative"],deck=f"ddeck{i:02}",numbers=label["numbers"])
    assert len(result)==len(raw)
    evidence=[]
    for (s,i), uid in people.items():
        c=cards[s,i]
        q, prior=original[uid]["question_info"], original[uid]["history_info"]
        assert len(prior)==199
        assert c["prior"]==sorted([t for t in prior if stamp(t)<stamp(q)],key=stamp,reverse=True)
        assert c["same"]==[ref(t) for t in prior if stamp(t)==stamp(q)]
        assert len(c["prior"])+len(c["same"])==len(prior)
        head,payload=dev[uid]["public"][1]["content"].split("\n学情记录\n")
        assert head==c["question"]=="当前题\n"+q
        assert c["visible"]==json.JSONDecoder().raw_decode(payload)[0]["可引用历史"]
        assert all(t in c["prior"] and ref(t)!=ref(q) for t in c["visible"])
        for arm in arms:
            x=result[arm,s,i]
            y=raw[arm,uid]
            assert x["text"]==y["content"]
            assert all(e["quote"] in x["text"] or not x["text"].strip() for e in x["evidence"])
            square=SQUARE.findall(x["text"])
            assert set(square)-{ref(q)}<=set(x["numbers"])
            old=[t for t in c["prior"] if ref(t) in x["refs"]]
            shown=[t for t in c["visible"] if ref(t) in x["refs"]]
            outside=sorted(set(x["numbers"])-{ref(t) for t in shown})
            absent=sorted(set(outside)-{ref(t) for t in old})
            n=len(y["tokens"])
            evidence.append(dict(**x, arm=arm, panel=s, pid=i, qid=ref(q), square=square, question=q,
                visible=shown, prior=old, same=sorted(set(c["same"])&set(x["refs"])),
                image="image_" in q, outside=outside, absent=absent,
                empty=not x["text"].strip(), n=n, capped=n==192 and y["tokens"][-1] not in (151643,151645)))
    return evidence,source


def measures(x):
    f=x["flags"]
    agc=bool(set(f)&set("AGC"))
    return {**{k:k in f for k in "DQRWGACPJKN"},
        "AGC":agc,"historical_AGC":agc and "N" not in f,
        "P_no_R":"P" in f and "R" not in f, "explicit":bool(x["numbers"]),
        "no_square":not x["square"], "D_no_id":"D" in f and "K" in f,
        "outside":bool(x["outside"]), "absent":bool(x["absent"]),
        "D_no_outside":"D" in f and not x["outside"] and bool(x["numbers"]),
        "Q_no_outside":"Q" in f and not x["outside"] and bool(x["numbers"]),
        "D_image":"D" in f and x["image"], "D_text":"D" in f and not x["image"],
        "D_or_AGC":"D" in f or agc, "D_or_P":"D" in f or "P" in f,
        "conservative":x["conservative"], "empty":x["empty"], "capped":x["capped"]}


def score(evidence, arms):
    out={}
    index={(x["panel"], x["pid"],x["arm"]):x for x in evidence}
    paired=[]
    for s,i in sorted({(s,i) for s,i,a in index}):
        q={index[s,i,a]["qid"] for a in arms}
        assert len(q)==1
        paired.append(dict(panel=s, pid=i, qid=q.pop(), **{a:measures(index[s,i,a]) for a in arms}))
    for size in [24,116,140]:
        g=[x for x in paired if size==140 or x["panel"]==str(size)]
        assert len(g)==size
        q=sorted({x["qid"] for x in g})
        group=np.array([q.index(x["qid"]) for x in g])
        samples=np.random.default_rng(SEED).integers(len(q),size=(B,len(q)))
        den=np.bincount(group)[samples].sum(1)
        keys=list(g[0][arms[0]])
        matches={}
        values={a:np.array([[int(x[a][k]) for x in g] for k in keys]) for a in arms}
        for j,target in enumerate(arms):
            for base in arms[:j]:
                stats={}
                for k,u,v in zip(keys, values[base],values[target],strict=True):
                    ratio=np.bincount(group,weights=v-u)[samples].sum(1)/den
                    ci=np.quantile(100*ratio,[.025,.975])
                    stats[k]=dict(a=int(u.sum()),b=int(v.sum()),both=int((v*u).sum()),
                        new=int((v>u).sum()),gone=int((v<u).sum()), neither=int(((1-v)*(1-u)).sum()),
                        pp=round(float(np.mean(v-u))*100,5),low=round(float(ci[0]),5),high=round(float(ci[1]),5))
                matches[f"{target}-{base}"]=stats
        out[str(size)]=dict(n=size,clusters=len(q),questions=q,draws=B,seed=SEED,pairs=matches)
    return paired,out


def main(argv):
    assert __debug__ and len(argv) in [1,2] and re.fullmatch(r"dscore\w+",argv[0])
    idx=len(argv)
    locks=[LOCK1,*argv[1:]]
    arms=["b0","select","brief"][:1+idx]
    evidence, source=verified(arms,idx,locks)
    paired, stats=score(evidence,arms)
    out=ROOT/argv[0]
    out.mkdir(exist_ok=False)
    lines(out/"evidence.jsonl",evidence)
    lines(out/"paired.jsonl",paired)
    dump(out/"summary.json",stats)
    for p in [SRC/"d_deal.py",SRC/"d_lock.py",SRC/"d_score.py",ROOT/f"dmarks{idx:02}"/"prior24.json"]:
        shutil.copy(p,out)
    dump(out/"verified.json",dict(time=datetime.now().astimezone().isoformat(),locks=locks,
        n=140,n_replies=len(evidence),source=source,api=0,steps=0,numpy=np.__version__,
        files={p.name:sha(p) for p in out.iterdir()}))
    print("verified",sha(out/"verified.json"))
    for n,s in stats.items():
        print(n,s["clusters"],{k:v["D"] for k,v in s["pairs"].items()})


if __name__=="__main__":
    main(sys.argv[1:])
