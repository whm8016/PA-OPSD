"""CPU, offline. Reconstruct treatment, verify all emitted tokens, read fixed diagnosis independently."""
import re,json,sys,traceback,shutil
from collections import Counter
import numpy as np
from tokenizers import Tokenizer
from direct import BASE,ROOT,sha,read,save,dump
from choices import INPUT,ORIG,PLAN,install
from pathlib import Path

def load(p):return json.loads(p.read_text("utf8"))
def ids(chat,tok):
    s="".join("<|im_start|>"+r["role"]+"\n"+r["content"]+"<|im_end|>\n" for r in chat)+"<|im_start|>assistant\n"
    return tok.encode(s,add_special_tokens=False).ids
def verify(path):
    source=BASE/"choices03"
    spec=load(path/"payload/spec.json")
    maker=install
    if sha(path/"payload/dev_ask.jsonl")==load(source/"config.json")["files"]["dev_ask.jsonl"]:
        from choices_v2 import install2 as maker
    else:
        source=BASE/"choices02"
    small=spec["mode"]=="smoke";s=spec["fixed"]
    assert all(sha(path/"payload"/k)==v for k,v in s["files"].items())
    assert s["plan"]==sha(PLAN)
    assert s["files"]["old.tgz"]==load(ROOT/"plan_bridge_20261216_r1/bundle.json")["sha256"]
    assert s["old"]==sha(ORIG/"uniform/generate/responses.jsonl")
    ret=load(path/"returned.json");r=path/"result"
    assert ret["exit"]==0 and sha(path/"return.tar")==ret["archive"] and all(sha(path/k)==v for k,v in ret["files"].items())
    conf=load(r/"config.json");done=load(r/"done.json")
    assert conf["spec"]==sha(path/"payload/spec.json") and conf["adapter"]==s["adapter"] and not conf["training"]
    assert conf["updates"]==conf["api"]==done["updates"]==done["api"]==0
    tokfile=Path(".codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json")
    assert sha(tokfile)==s["base"]["tokenizer.json"]
    tok=Tokenizer.from_file(str(tokfile))
    old=read(ORIG/"uniform/generate/responses.jsonl")
    if small:assert old[:4]==read(r/"replay.jsonl")
    counts={};allrows=[]
    for stage in (("pilot","dev") if small else ("dev",)):
        pool=read(source/(stage+".jsonl"))
        if stage=="dev" and small:pool=pool[:4]
        for arm in ("ask","hint"):
            key=stage+"_"+arm
            expected=[maker(a,arm) for a in pool]
            assert read(path/"payload"/(key+".jsonl"))[:len(pool)]==expected
            got=read(r/(key+".jsonl"))
            assert len(got)==done["counts"][key]==len(pool)
            for a,b in zip(expected,got,strict=True):
                assert a["id"]==b["id"] and a["prediction"]==b["prediction"]
                assert b["prompt"]==ids(a["public"],tok)
                if "prefix" in s:
                    prefix=tok.encode(s["prefix"][arm],add_special_tokens=False).ids
                    assert len(prefix)==5 and b["prefix"]==prefix and b["tokens"]==prefix+b["generated"]
                    assert len(b["generated"])<=187 and s["control"]==sha(BASE/"动作控制约定.md")
                assert len(b["tokens"])<=192 and b["content"]==tok.decode(b["tokens"],skip_special_tokens=True)
            if not small:assert read(path/"payload"/("probe_"+arm+".jsonl"))==got[:4]
            counts[key]=dict(n=len(got),empty=sum(not x["content"].strip() for x in got),cap=sum(len(x["tokens"])==192 for x in got),
                           max_in=max(len(x["prompt"]) for x in got),asks=sum("？" in x["content"] or "?" in x["content"] for x in got))
        left,right=(read(r/(stage+"_"+arm+".jsonl")) for arm in ("ask","hint"))
        machine=read(source/(stage+"_policy.jsonl"))[:len(left)]
        for a,b,m in zip(left,right,machine,strict=True):
            assert a["id"]==b["id"]==m["id"] and a["prediction"]==b["prediction"]==m["prediction"]
            allrows.append(dict(stage=stage,u=m["u"],q=m["q"],id=a["id"],prediction=a["prediction"],
                card=m["card"],choice=m["choice"],ask=a["content"],hint=b["content"]))
    # Fixed diagnosis from the deployed card is unchanged. No semantic judge.
    gold=read(ROOT/"gold_evidence_first/inputs_v1/dev_references.jsonl")
    labels=load(ROOT/"bridge_opd_20261213_r3/diagnosis.json")["labels"]
    mat=np.zeros((4,4),dtype=int)
    for a,b in zip(gold[:len(left)],left,strict=True):
        assert a["sample_id"]==b["id"]
        mat[labels.index(a["target"]["diagnosis"]),labels.index(b["prediction"])]+=1
    n=mat.sum(1)
    diag=dict(labels=labels,confusion=mat.tolist(),support=n.tolist(),recall=(mat.diagonal()/n.clip(min=1)).tolist(),
            correct=int(mat.trace()),n=len(left),macro_f1=float((2*mat.diagonal()/(n+mat.sum(0)).clip(min=1)).mean()) if n.min() else None)
    if not small:assert diag["correct"]==111
    result=dict(counts=counts,diag=diag,identical=sum(a["ask"]==a["hint"] for a in allrows),sha=sha(path/"return.tar"),
        replay=4 if small else 0,api=0,updates=0)
    result["pass"]=not any(d["empty"] for d in counts.values()) if small else True
    return allrows,result

if __name__=="__main__":
    path=BASE/sys.argv[1]
    assert path.name.isidentifier() and not (path/"verified.json").exists()
    out=BASE/sys.argv[2];out.mkdir()
    shutil.copyfile(__file__,out/"teach_check.py")
    save(out/"config.json",dict(run=path.name,api=0,steps=0))
    save(out/"status.json",dict(status="running"))
    try:
        allrows,result=verify(path)
        dump(out/"samples.jsonl",allrows)
        save(out/"verified.json",result)
        save(path/"verified.json",result)
    except Exception:
        (out/"run.log").write_text(traceback.format_exc(),encoding="utf8")
        save(out/"status.json",dict(status="failed"))
        raise
    (out/"run.log").write_text("Local audit, zero API.",encoding="utf8")
    save(out/"status.json",dict(status="done"))
    print(result)
