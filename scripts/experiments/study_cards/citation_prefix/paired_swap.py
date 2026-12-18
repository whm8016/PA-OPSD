"""Training-only two-view local control. Keep the actual generated prefix fixed."""
import json
import sys
from pathlib import Path
from .trace import TOK, Tokenizer, fields, read, load, write, sha, digits, locate
from .rank_audit import status


def swap(public, choices, slot, table):
    system, user = public
    head, card, end = fields(user["content"])
    history = list(card["可引用历史"])
    prefix = slot["prefix"]
    pos, neg = set(slot["pos"]), set(slot["neg"])
    assert pos and neg and pos.isdisjoint(neg)
    candidates = []
    for j, s in enumerate(history):
        q = s.splitlines()[0][1:-1]
        if q not in choices or not q.startswith(prefix):
            continue
        token = table[q[len(prefix)]]
        assert token in pos | neg and (not choices[q] or token in pos)
        candidates.append((j, token in pos))
    i, is_positive = candidates[0]
    other = next(j for j, positive in candidates if positive != is_positive)
    def update(items):
        info = dict(card, 可引用历史=items)
        content = head + "学情记录\n" + json.dumps(info,ensure_ascii=False) + "\n预测诊断：" + end
        return [system, dict(user, content=content)]
    assert update(history) == public
    history[i], history[other] = history[other], history[i]
    return update(history), (i, other)


def audit(p, out):
    out.mkdir()
    tok = Tokenizer.from_file(str(TOK))
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    ids = digits(enc)
    archive = p/"package01/inputs/sft420.jsonl"
    options = p/"prepare02/choices.jsonl"
    data, labels = read(archive), read(options)
    rank = load(p/"rank01/summary.json")
    assert len(data)==420 and sha(archive)==rank["train"] and sha(options)==rank["choices"]
    report = dict(code=sha(Path(__file__)), inputs=sha(archive), options=sha(options), rank=sha(p/"rank01/summary.json"))
    def prompt(messages):
        return enc("".join("<|im_start|>"+m["role"]+"\n"+m["content"]+"<|im_end|>\n" for m in messages)+"<|im_start|>assistant\n")
    def records(pub):
        return fields(pub[1]["content"])[1]["可引用历史"]
    for arm in ("teacher","evidence"):
        path = p/arm/"rollouts.jsonl"
        assert sha(path)==rank[arm]["rollouts"]
        results=[]
        for i, (r,z,row) in enumerate(zip(data,labels,read(path),strict=True),1):
            assert r["id"]==z["id"]==row["id"]
            d=row["decision"]
            pub=r["public"]
            assert prompt(pub)==row["prompt"]
            if not d:
                results.append(dict(i=i,active=False))
                continue
            choices=z["choices"]
            short=locate(row["tokens"][:d["k"]]+[0],tok.decode,ids,choices)
            assert all(d[k]==v for k,v in short.items())
            new,positions=swap(pub,choices,short,ids)
            a,b=records(pub),records(new)
            assert sorted(a)==sorted(b) and sum(s!=t for s,t in zip(a,b))==2
            assert set(choices.values())=={0,1}
            stats=[status(h,choices,d,ids) for h in (a,a[::-1],b)]
            assert stats[0]["first_digit"]!=stats[2]["first_digit"]
            x=prompt(new)
            assert len(x)+short["k"]+1<=32768
            results.append(dict(i=i,active=True,indices=positions,k=d["k"],new_prompt=x,
                prefix=row["tokens"][:d["k"]],pos=d["pos"],neg=d["neg"],
                first=[r["first_digit"] for r in stats],raw=[r["first_raw_digit"] for r in stats],
                delta=len(x)-len(row["prompt"])))
        write(out/(arm+".jsonl"),results)
        active=[x for x in results if x["active"]]
        assert len(active)==rank[arm]["n"]
        report[arm]=dict(n=len(active),first=[sum(r["first"][j] for r in active) for j in range(3)],
                         raw=[sum(r["raw"][j] for r in active) for j in range(3)],
                         min_delta=min(x["delta"] for x in active),max_delta=max(x["delta"] for x in active),
                         trajectories=sha(path))
        print(arm,report[arm])
    (out/"summary.json").write_text(json.dumps(report,indent=2),"utf8")


if __name__=="__main__":
    audit(*map(Path,sys.argv[1:]))
