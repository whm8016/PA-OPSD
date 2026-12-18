"""Audit whether first compatible evidence satisfies the local target, holding the gate fixed."""
import json
import sys
from pathlib import Path
from .trace import TOK, Tokenizer, fields, read, load, write, sha, digits, locate
from .effects import ARMS


def status(history, choices, decision, ids):
    prefix = decision["prefix"]
    usable = {q:y for q,y in choices.items() if q.startswith(prefix)}
    rows = [s.splitlines()[0][1:-1] for s in history]
    ordered = [q for q in rows if q in usable]
    assert len(ordered)==len(usable) and set(ordered)==set(usable)
    next_id = {q:ids[q[len(prefix)]] for q in ordered}
    pos, neg = [set(decision[k]) for k in ("pos","neg")]
    assert pos == {next_id[q] for q,y in usable.items() if y}
    assert neg == set(next_id.values()) - pos and pos and neg
    return dict(first_true=bool(usable[ordered[0]]),last_true=bool(usable[ordered[-1]]),
                first_digit=next_id[ordered[0]] in pos, last_digit=next_id[ordered[-1]] in pos,
                single=len(pos)==1,
                first_equivalent={next_id[ordered[0]]}==pos,
                sorted_labels=[usable[q] for q in ordered]==sorted(usable.values(), reverse=True),
                random_digit=sum(v in pos for v in next_id.values())/len(ordered),
                first_raw=rows[0]==ordered[0], first_raw_digit=rows[0].startswith(prefix)
                and len(rows[0])>len(prefix) and ids[rows[0][len(prefix)]] in pos)


def main(p,out):
    tok=Tokenizer.from_file(str(TOK))
    enc=lambda t:tok.encode(t,add_special_tokens=False).ids
    ids=digits(enc)
    out.mkdir()
    src=p/"package01/inputs/sft420.jsonl"
    options=p/"prepare02/choices.jsonl"
    data, labels=read(src), read(options)
    assert len(data)==420
    report=dict(code=sha(Path(__file__)),train=sha(src),choices=sha(options))
    for arm in ARMS:
        f=p/arm/"rollouts.jsonl"
        assert sha(f)==load(p/arm/"proof.json")["rollouts"]
        assert sha(options)==load(p/arm/"config.json")["choices"]
        active=[]
        for i,(r, z, row) in enumerate(zip(data,labels,read(f),strict=True),1):
            assert r["id"]==z["id"]==row["id"]
            text="".join("<|im_start|>"+m["role"]+"\n"+m["content"]+"<|im_end|>\n" for m in r["public"])+"<|im_start|>assistant\n"
            assert enc(text)==row["prompt"]
            d=row["decision"]
            if not d:
                continue
            choices=z["choices"]
            slot=locate(row["tokens"],tok.decode,ids,choices)
            assert all(d[k]==v for k,v in slot.items())
            history=fields(r["public"][1]["content"])[1]["可引用历史"]
            s=status(history,choices,d,ids)
            backwards=status(history[::-1],choices,d,ids)
            assert backwards["first_digit"]==s["last_digit"]
            if arm=="evidence":
                assert max(d["pos_grad"])<=0<=min(d["neg_grad"])
            active.append(dict(i=i,**s))
        write(out/(arm+".jsonl"),active)
        report[arm]=dict(n=len(active),rollouts=sha(f),**{k:sum(x[k] for x in active) for k in s})
        print(arm,report[arm])
    (out/"summary.json").write_text(json.dumps(report,indent=2),"utf8")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
