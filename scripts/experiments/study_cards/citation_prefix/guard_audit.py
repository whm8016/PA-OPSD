"""Exhaustively test all candidate prefixes and reproduce guarded decisions on archived trajectories."""
from .run import protected_choices
from .trace import BASE, TOK, Tokenizer, digits, locate, OLD, ALIGN, read, sha, write, fields, load, json, sys, Path, Counter


def conflicts(options, good, table, decode):
    found = []
    prompt = "你之前在["
    for prefix in sorted({q[:k] for q in options for k in range(len(q))}):
        seq = [ord(x)+1000000 for x in prompt]+[table[v] for v in prefix]+[table["0"]]
        def unpack(ts):
            return "".join(chr(k-1000000) if k>=1000000 else decode([k]) for k in ts)
        d = locate(seq, unpack, table, options)
        if d is None or d["prefix"] != prefix:
            continue
        for q in good:
            if q.startswith(prefix) and len(q)>len(prefix) and table[q[len(prefix)]] in d["neg"]:
                found.append(dict(prefix=prefix, q=q))
    return found


def run(src, out):
    assert __debug__
    out.mkdir()
    tok=Tokenizer.from_file(str(TOK))
    table=digits(lambda x:tok.encode(x,add_special_tokens=False).ids)
    old=load(src/"summary.json")
    summary={}
    for split, official in [("train",OLD/"panel01/train.jsonl"),("dev",ALIGN/"panel01/inputs/dev.jsonl")]:
        panel=read(official)
        stats=summary[split]={}
        meta=[]
        changes=[]
        for x,b in zip(panel,read(src/(split+"42.jsonl")),strict=True):
            good={v.splitlines()[0][1:-1] for v in fields(x["public"][1]["content"])[1]["可引用历史"] if v.endswith("结果: 正确")}-{b["q"]}
            c=b["choices"]
            safe=protected_choices(c,good)
            if c!=safe:
                changes.append(dict(i=b["i"],original=c,omitted=sorted(good-set(c)),conflicts=conflicts(c,good,table,tok.decode)))
            assert not conflicts(safe,good,table,tok.decode)
            meta.append((x["id"],c,safe))
        write(out/(split+"_fallback.jsonl"),changes)
        stats["fallback"]=len(changes)
        stats["old_conflicts"]=sum(bool(t["conflicts"]) for t in changes)
        stats["new_conflicts"]=0
        assert len(changes)==(6 if split=="train" else 1)
        for seed, d in [(42,BASE),(314,BASE.parent.parent/"grounded_replication_20261216_r1/joint314"),(2718,BASE.parent.parent/"grounded_replication_20261216_r1/joint2718")]:
            f=d/("rollouts.jsonl" if split=="train" else "generate/responses.jsonl")
            assert sha(f)==old[split][str(seed)]["sha"]
            raw={z["id"]:z for z in read(f)}
            evidence=[]
            for (uid,c,safe),b in zip(meta,read(src/(split+str(seed)+".jsonl")),strict=True):
                seq=raw[uid]["tokens"]
                assert b["choices"]==c and locate(seq,tok.decode,table,c)==b["decision"]
                gate=locate(seq,tok.decode,table,safe)
                assert gate is None or gate==b["decision"]
                evidence.append(dict(i=b["i"],id=uid,decision=gate,removed=b["decision"] is not None and not gate,
                    digit=b["digit"] if gate else "skip",completed=b["source"],passed=b["only_success"]))
            write(out/(split+str(seed)+".jsonl"),evidence)
            stats[seed]=dict(n=len(evidence),active=sum(bool(t["decision"]) for t in evidence),
                removed=[t["i"] for t in evidence if t["removed"]],
                digits=Counter(t["digit"] for t in evidence if t["decision"]))
        print(split,stats)
    summary.update(source=sha(src/"summary.json"),entry=sha(Path(__file__).with_name("run.py")),code=sha(Path(__file__)))
    (out/"summary.json").write_text(json.dumps(summary,indent=2),"utf8")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
