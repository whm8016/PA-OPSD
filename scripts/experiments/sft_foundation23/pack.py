"""Local-only validation pack; reference labels never go in training/dev generation inputs."""
import sys,re
from .common import *
from .readout import old
from ..history_retrieval420.live import cc, fields

def build(out):
    data_root=V/"pack01/v4"
    pub=B/"live_harness_20261222_r1/pool01/public.jsonl"
    raw={x["sample_id"]:cc.unpack(x) for x in rows(pub)}
    oracle_gold=gold()
    assert len(raw)==560
    assert sha(data_root/"sft420.jsonl")==read(V/"train01_formal/config.json")["files"]["sft420.jsonl"]
    assert sha(O/"probe02/fit.jsonl")==read(O/"probe02/manifest.json")["fit"]
    full=rows(data_root/"sft420.jsonl")
    fit=rows(O/"probe02/fit.jsonl")
    assert {x["id"] for x in fit} <= {x["id"] for x in full}
    assert [x["id"] for x in fit]==read(B/"pedagogical_planning/structure128_20261220_r1/data01/panel.json")["fit"]
    prior={z["id"]:z for z in rows(B/"reliable128_20261221_r1/final01/fit.jsonl")}
    report={}
    for variant,src in [("A",fit),("V4",full)]:
        d=out/variant
        d.mkdir()
        ad,dev,answers,weight=old(variant)
        training=[]
        check=[]
        gen=[]
        hist=ties=0
        repeats=[]
        orig=rows(ad.parent/"rollouts.jsonl")
        assert len(orig)==len(src)==(128 if variant=="A" else 420)
        ids=[set(),set()]
        qs=[set(),set()]
        for j,x in enumerate(src+dev):
            k=x["id"]
            s=int(j>=len(src))
            item={a:x[a] for a in ["id","prediction","public"]}
            current,h=raw[k]
            assert len(h)==199 and all(fields(t)["date"]<=fields(current)["date"] for t in h)
            txt=x["public"][1]["content"]
            assert txt.startswith("当前题\n"+current+"\n学情记录\n")
            logs=json.loads(txt.split("学情记录\n")[1].splitlines()[0])["可引用历史"]
            assert all(rec in h for rec in logs)
            for rec in logs:
                if fields(rec)["qid"]==fields(current)["qid"]:
                    assert variant=="A" and fields(rec)["date"] < fields(current)["date"]
                    repeats.append(dict(id=k,old=rec,current=current))
            hist+=len(logs)
            ties+=sum(fields(t)["date"]==fields(current)["date"] for t in logs)
            ids[s].add(k.split("||")[0])
            qs[s].add(fields(current)["qid"])
            p=prompt(x["public"])
            if not s:
                text=x["content"]
                if variant=="A":
                    assert text==prior[k]["content"]
            else:
                assert set(x)=={"id","prediction","public"}
                text=oracle_gold[k]["content"]
                ans=answers[j-len(src)]
                assert ans["prompt"]==p and ans["id"]==k
                gen.append(dict(item,prompt=p))
            y=encode(text)+[151645]
            assert 1<len(y) and not set(y[:-1]) & {151645,151643,151644} and len(p)+max(384,len(y))<32768
            row=dict(item,prompt=p,target=y,content=text,split="dev" if s else "train")
            if not s:
                assert orig[j]["id"]==k and orig[j]["prompt"]==p
                assert y==orig[j]["gold" if variant=="A" else "tokens"]
                training.append(row)
            check.append(row)
        assert not (ids[0]&ids[1] or qs[0]&qs[1]) and len(qs[1])==92
        assert len(set(r["id"] for r in check))==len(check)
        save(d/"train.jsonl",training)
        save(d/"dev.jsonl",gen)
        save(d/"check.jsonl",check)
        save(d/"prior_attempts.jsonl",repeats)
        m=dict(pin=weight,code=sha(Path(__file__)),pub=sha(pub),reference=sha(REF),q=list(map(len,qs)),
               n_train=len(training),n_dev=len(dev),tokens=sum(len(x["target"]) for x in training),history=hist,same_time=ties,prior_attempts=len(repeats),
               max_train=max(len(x["target"]) for x in training),over192=sum(len(x["target"])>192 for x in training),
               hashes={f:sha(d/f) for f in ["train.jsonl","dev.jsonl","check.jsonl"]})
        report[variant]=m
        print(variant,m)
    dump(out/"verified.json",report)
if __name__=="__main__":
    build(Path(sys.argv[1]))
