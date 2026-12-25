"""Post-training CPU audit. Original payloads and verified outputs are read-only."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
import shutil
from statistics import mean, median
import traceback

from . import BASE, LOSS, PINS, ROOT, dump, lines, qid, read, rows, sha
from .__main__ import log, stage
from .audit import verify
from .design import encode, ids, tokenizer

DIRS={"joint":LOSS/"b0_fit01","select":ROOT/"select_fit01","brief":ROOT/"brief_fit01"}
D=("select","brief")


def split_prompt(messages):
    assert [m["role"] for m in messages]==["system","user"]
    pre,tail=messages[1]["content"].split("\n学情记录\n",1)
    card,suffix=tail.split("\n预测诊断：",1)
    obj=json.loads(card)
    history=obj.pop("可引用历史")
    return (messages[0],pre,obj,suffix),history


def history_difference(snapshot,selected):
    source,original=split_prompt(snapshot["joint"])
    n=Counter()
    meta=[]
    assert len(original)==len({s.splitlines()[0] for s in original})
    assert all(s.endswith(("结果: 正确","结果: 错误")) for s in original)
    for s in original:
        l=s.splitlines()
        meta.append((l[0][1:-1],"\n".join([l[0],l[-2],l[-1]]),s.endswith("结果: 正确")))
        assert len(l)>3 and l[-2].startswith("时间:")
    assert (selected is not None)==any(m[2] for m in meta)
    if selected is not None: assert any(m[0]==selected and m[2] for m in meta)
    n["original"]=len(original)
    n["correct"]=sum(int(m[2]) for m in meta)
    n["wrong"]=n["original"]-n["correct"]
    for arm in D:
        other,hist=split_prompt(snapshot[arm])
        assert other==source
        for (q,cut,good),x,full in zip(meta,hist,original,strict=True):
            keep=arm=="select" and q==selected
            assert x==(full if keep else cut)
            n[arm+"_kept"]+=int(keep)
            if not keep: n[arm+("_removed_correct" if good else "_removed_wrong")]+=1
    return dict(n)


def paired_deployment(ref,x):
    ans=[]
    for b,a in zip(ref,x,strict=True):
        assert all(a[k]==b[k] for k in ("id","prompt","prediction"))
        assert tokenizer().decode(a["tokens"],skip_special_tokens=True)==a["content"]
        assert 0<len(a["tokens"])<=192
        ans.append({"id":a["id"],"same_text":a["content"]==b["content"],
                    "same_tokens":a["tokens"]==b["tokens"],"generated":len(a["tokens"]),
                    "last":a["tokens"][-1],"empty":not a["content"].strip(),
                    "at_limit":len(a["tokens"])==192,
                    "at_limit_no_eos":len(a["tokens"])==192 and a["tokens"][-1] not in (151645,151643)})
    return ans


def summary(z):
    return dict(n=len(z),total=sum(z),mean=mean(z),median=median(z),minimum=min(z),maximum=max(z))


def train_stats(path,reference,roll):
    result=path/"result"
    v=read(path/"verified.json")
    ret=read(path/"returned.json")
    done=read(result/"done.json")
    cfg=read(path/"payload/bind.json")
    assert sha(path/"return.tar")==ret["archive"] and ret["exit"]==0
    assert all(sha(path/file)==digest for file,digest in ret["files"].items())
    assert all(sha(path/"payload"/file)==digest for file,digest in cfg["sha"].items())
    assert all(sha(path/"payload"/file)==sha(DIRS["joint"]/"payload"/file)
               for file in ("code.zip","gpu.py","learn.py","original.py","dev.jsonl"))
    assert cfg["parent"]==BASE==done["teacher"] and done["seed"]==42
    assert v["student"]==sha(result/"adapter/adapter_model.safetensors")
    assert v["sha"]==sha(result/"responses.jsonl") and v["passed"]
    assert cfg["arm"]=="joint" and cfg["method"]=="forward3" and v["deterministic"]
    assert done["params"]==392 and len(done["norms"])==196
    assert math.isclose(v["effective_l2"],math.sqrt(sum(x["frobenius"]**2 for x in done["norms"].values())))
    sup=rows(result/"supervision.jsonl")
    steps=rows(result/"steps.jsonl")
    assert len(sup)==len(steps)==done["steps"]==32
    for i,(s,t) in enumerate(zip(sup,steps,strict=True),1):
        assert s["step"]==t["batch"]==i and s["seed"]==42+(i-1)*4
        assert s["teacher_gradients"]==0 and t["updated"] and t["base_equal"]
        assert s["lr"]==5e-5 and s["batch"]==4 and s["deterministic"]
        assert min(s["student_change"],s["ce_norm"],s["kd_norm"],t["logit_delta"],t["grad"])>0
    for i,(a,b) in enumerate(zip(roll,reference,strict=True)):
        assert all(a[k]==b[k] for k in ("id","prompt","gold","keep","weight"))
        assert math.isclose(a["weight"],0.5,abs_tol=3e-8,rel_tol=0)
        assert math.isclose(a["loss"],a["ce"]+a["weight"]*a["kl"],abs_tol=1e-7)
        assert len(a["gold"])==len(a["ce_gradient"])==sum(a["keep"])
        assert len(a["tokens"])==len(a["kl_gradient"])<=192
        if i<4: assert all(a[k]==b[k] for k in ("tokens","ce_gradient","ce"))
    return dict(verified=sha(path/"verified.json"),receipt=sha(path/"returned.json"),
                adapter=v["student"],responses=v["sha"],device=done["gpu"],torch=done["torch"],
                seed=42,steps=len(steps),effective_l2=v["effective_l2"],teacher=done["teacher"],
                teacher_gradients=sum(x["teacher_gradients"] for x in sup),
                teacher_equal_steps=sum(x["base_equal"] for x in steps),
                min_ce=min(x["ce_norm"] for x in sup),min_kl=min(x["kd_norm"] for x in sup),
                min_step_change=min(x["student_change"] for x in sup),
                step1=sup[0],first_grad_relative_error_max=max(sup[0]["checks"]),
                different_first_kl_rows=sum(a["kl_gradient"]!=b["kl_gradient"] for a,b in zip(roll[:4],reference[:4])),
                ce_positions=sum(len(x["gold"]) for x in roll),
                online_positions=sum(len(x["tokens"]) for x in roll),
                same_rollouts=sum(a["tokens"]==b["tokens"] for a,b in zip(roll,reference,strict=True)),
                first_kl_value=[a["kl"] for a in roll[:4]],
                weight_roundoff_rows=sum(a["weight"]!=0.5 for a in roll))


def audit(dest):
    original={}
    for arm in D:
        for job in (ROOT/(arm+"_smoke01"),DIRS[arm]):
            before={p:sha(job/p) for p in ("verified.json","citations.jsonl","audit.json")}
            assert verify(job)==read(job/"verified.json")
            assert all(sha(job/p)==h for p,h in before.items())
            original[job.name]=before
            log(dest,"original_verified",input_job=job.name)
    roll={a:rows(p/"result/rollouts.jsonl") for a,p in DIRS.items()}
    train={a:rows(p/"payload/fit.jsonl") for a,p in DIRS.items()}
    ans={a:rows(p/"result/responses.jsonl") for a,p in DIRS.items()}
    dev=rows(DIRS["joint"]/"payload/dev.jsonl")
    panel=rows(DIRS["brief"]/"panel.jsonl")
    assert panel==rows(DIRS["select"]/"panel.jsonl")
    assert len(panel)==len({x["id"] for x in panel})==128 and len({x["id"] for x in dev})==len(dev)==140
    assert not {r["id"] for r in panel}.intersection({x["id"] for x in dev})
    assert all(len(train[a])==len(roll[a])==128 and len(ans[a])==140 for a in DIRS)
    assert [x["id"] for x in panel]==[r["id"] for r in train["joint"]]
    details=[]
    for i,p in enumerate(panel):
        key=p["id"]; selected=p["rank"]["near"]
        fields={a:train[a][i]["teacher"] for a in DIRS}
        h=history_difference(fields,selected)
        lens={}
        for a in DIRS:
            x=train[a][i]; y=roll[a][i]
            assert all(x[k]==train["joint"][i][k] for k in ("id","public","prediction","content"))
            assert x["id"]==key==y["id"] and y["prompt"]==encode(x["public"])
            assert ids(x["content"])+[151645]==y["gold"]
            assert fields[a]==p["messages"][a] and encode(fields[a])==y["teacher"]
            lens[a]=len(y["teacher"])
            assert lens[a]==p["lengths"][a]
        assert lens["brief"]<=lens["select"]<=lens["joint"]
        details.append(dict(ix=i,id=key,current=p["current"],near=selected,history=h,
                            kind=p["rank"]["ranks"][selected]["kind"] if selected else "none",
                            teacher_tokens=lens,student_tokens=len(roll["joint"][i]["prompt"])))
    totals=Counter()
    for r in details: totals.update(r["history"])
    stats={a:train_stats(p,roll["joint"],roll[a]) for a,p in DIRS.items()}
    dep={a:paired_deployment(ans["joint"],ans[a]) for a in DIRS}
    for x,r in zip(dev,ans["joint"],strict=True):
        assert x["id"]==r["id"] and x["prediction"]==r["prediction"] and encode(x["public"])==r["prompt"]
    token_info={}
    for a in DIRS:
        n=[r["teacher_tokens"][a] for r in details]
        ref=[r["teacher_tokens"]["joint"] for r in details]
        token_info[a]=dict(length=summary(n),removed=summary([x-y for x,y in zip(ref,n,strict=True)]),
                         removed_fraction=1-sum(n)/sum(ref),changed=sum(x!=y for x,y in zip(ref,n,strict=True)),
                         changed_ids=sum(x["teacher"]!=y["teacher"] for x,y in zip(roll["joint"],roll[a],strict=True)))
    citation={a:rows(DIRS[a]/"citations.jsonl") for a in D}
    pairs={}
    for a in D:
        pairs[a]={}
        for k in ("n","outside","wrong_only","visible","recoverable","absent"):
            change=[int(bool(r["treatment"][k]))-int(bool(r["control"][k])) for r in citation[a]]
            pairs[a][k]=dict(gain=change.count(1),loss=change.count(-1),delta=sum(change))
    official_input=[read(DIRS[a]/"audit.json")["diagnosis_fixed_offline"] for a in D]
    assert official_input[0]==official_input[1]
    out=dict(training=stats,original=original,strict_history=read(DIRS["select"]/"preflight.json"),
             teacher_tokens=token_info,card_records=dict(totals),paired_citation=pairs,
             strict_citation={a:read(DIRS[a]/"audit.json")["strict_citation"] for a in D},
             student_train_tokens=summary([x["student_tokens"] for x in details]),
             fixed_diagnosis_offline=official_input[0],
             development={a:{k:sum(r[k] for r in data) for k in ("same_text","same_tokens","empty","at_limit","at_limit_no_eos","generated")} for a,data in dep.items()},
             dev_questions=len({qid(x) for x in dev}),dev_train_question_overlap=len({qid(x) for x in dev}&{r["current"] for r in details}),
             same_select_brief=sum(x["content"]==y["content"] for x,y in zip(ans["select"],ans["brief"],strict=True)),
             api=0,official_scores=0,additional_training=0)
    dump(dest/"summary.json",out)
    lines(dest/"training.jsonl",details)
    lines(dest/"deployment.jsonl",[dict(group=a,**r) for a,data in dep.items() for r in data])
    digest={p:sha(dest/p) for p in ("summary.json","training.jsonl","deployment.jsonl","fit_review.py")}
    dump(dest/"complete.json",dict(sha=digest,inputs={str(k):v for k,v in PINS.items()}))
    print(out["teacher_tokens"],out["card_records"],out["development"],out["paired_citation"],flush=True)

if __name__=="__main__":
    if not __debug__: raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("stage")
    dest=stage(p.parse_args().stage)
    dest.mkdir(exist_ok=False)
    shutil.copyfile(Path(__file__),dest/"fit_review.py")
    log(dest,"start")
    try:
        audit(dest)
        log(dest,"done")
    except BaseException as err:
        log(dest,"failed",reason=type(err).__name__,trace=traceback.format_tb(err.__traceback__))
        raise
