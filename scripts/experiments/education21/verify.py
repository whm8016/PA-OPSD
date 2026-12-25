"""Referee for the CPU historical replay. No models or evaluation APIs."""
from collections import Counter,defaultdict
from datetime import datetime
from itertools import groupby
from pathlib import Path
import json, math, shutil, sys, traceback, re
import numpy as np
from scipy.special import expit
from .run import ARMS, save, lines, score
from .records import OUT, TRAIN, TABLE, PANEL, EXPECTED, inputs, replay, sha

def read(p):
    return json.loads(p.read_text("utf8"))

def rows(p):
    return list(map(json.loads,p.read_text("utf8").splitlines()))

def replay_check(run,out):
    st=read(run/"status.json")
    assert st["state"]=="done" and all(sha(run/f)==v for f,v in st["sha256"].items())
    assert all(sha(p)==h for p,h in EXPECTED.items())
    for name in ["records.py","run.py"]:
        assert sha(run/"code"/name)==sha(Path(__file__).parent/name)
    ids=read(PANEL)["fit"]
    table={r["question_id"]:r["cluster"] for r in rows(TABLE)}
    corpus={r["sample_id"]:r["messages"][1]["content"] for r in rows(TRAIN)}
    trace=rows(run/"trace.jsonl")
    cards=rows(run/"teacher.jsonl")
    expected={}
    full=defaultdict(list)
    stats=Counter()
    candidate=[]
    for u,sid in enumerate(ids):
        msg=corpus[sid]
        past,rest=msg.split("### CURRENT QUESTION\n")
        cur=rest.split("### MEMORY QUERIES")[0]
        cutoff=cur.strip().split("\n时间: ")[1].splitlines()[0]
        seen={}
        entries=[]
        for j,m in enumerate(re.finditer(r"(?m)^\[(\d+)\]\n[\s\S]*?^时间: (.*)\n结果: (正确|错误)",past),1):
            q,t,y=m.groups()
            stats["records"]+=1
            dt=datetime.fromisoformat(t)
            if dt>=datetime.fromisoformat(cutoff):
                stats["ties"]+=1
                assert dt==datetime.fromisoformat(cutoff)
                continue
            cluster=table[q]
            label=int(y=="正确")
            assert j<=199
            if seen.setdefault(cluster,dt)<dt:continue
            entries.append((j,dt,label,q,cluster))
            stats["first"]+=1
            if dt.year==2021:
                expected[u,j]=dict(u=u,j=j,t=dt.isoformat(timespec="microseconds"),y=label,q=q,cluster=cluster)
        assert j==199
        assert [j for j,*_ in entries]==sorted(trace[u]["all"])
        cutoff3=sorted({r[1] for r in entries})[-3]
        tail=[r for r in entries if r[1]>=cutoff3]
        assert sorted(trace[u]["recent"])==[r[0] for r in tail]
        def fact(vals):
            return f'{len(vals)}次中答对{sum(z[2] for z in vals)}次'
        assert fact(entries) in cards[u]["teacher_text"] and fact(tail) in cards[u]["teacher_text"]
        assert cards[u]["sample_id"]==sid and not re.search(r"\d+题|\[\d+\]",cards[u]["teacher_text"])
        full[u]=entries
        recent=[list(g) for _,g in groupby(tail,lambda x:x[1])]
        candidate.append(dict(sample_id=sid,teacher_text="相似题面只看最早一批。"+
          f"严格早于本题的作答{fact(entries)}，最近三批依次为"+"、".join(fact(g) for g in recent)+
          "。仅用于调整引导，一次问一步。勿复述统计、题号或推断学生的解题过程。"))
    assert len(full)==128
    pred=rows(run/"forecasts.jsonl")
    assert len(pred)==len(expected)
    assert {(x["u"],x["j"]) for x in pred}==set(expected)
    assert all(x[k]==v for x in pred for k,v in expected[x["u"],x["j"]].items())
    cum={};once={}; errors=[]
    for (u,t),it in groupby(pred,lambda x:(x["u"],x["t"])):
        b=list(it)
        w=cum.get(u,[1/3]*3);o=once.get(u,w)
        mult=[1.,1.,1.]
        for x in b:
            ps=[x[z] for z in "BCE"]
            errors.extend(abs(x["weights"][i]-val) for i,val in enumerate(w))
            errors.extend(abs(x[k]-sum(p*q for p,q in zip(ps,weights))) for k,weights in
                          zip("FOI",([1/3]*3,o,w)))
            for i,p in enumerate(ps):
                mult[i]*=(p if x["y"] else 1-p)**(1/len(b))
        nxt=[p*q for p,q in zip(w,mult)]
        cum[u]=[g/sum(nxt) for g in nxt]
        once.setdefault(u,cum[u])
    assert max(errors)<1e-11
    stats["max_mixture_error"]=max(errors)
    print(dict(stats),flush=True)
    ppl=inputs()
    feat={}
    for p in ppl:
        for e,components in replay(p):
            if (e["u"],e["j"]) in expected:
                feat[e["u"],e["j"]]=[z for z in components]
    stats["max_refit_delta"]=0.
    aud=[]
    for k in range(4):
        tr=rows(run/f"rows{k}.jsonl")
        assert all(z["k"]!=k for z in tr)
        columns=read(run/f"columns{k}.json")
        assert len(columns)==len(set(columns))
        for g in range(4):
            us={i for i in range(128) if i%4==g}
            for m in range(1,6):
                mon=f"2021-{m:02}"
                model=np.load(run/f"m_{k}_{g}_{mon}.npz")
                fit={i for i,x in enumerate(tr) if x["u"] not in us and x["t"][:7]<mon}
                test={i for i,x in enumerate(pred) if x["u"] in us and x["t"][:7]==mon and x["k"]==k}
                assert fit==set(model["fit"]) and test==set(model["test"])
                assert not {tr[i]["cluster"] for i in fit}&{pred[i]["cluster"] for i in test}
                for num,a in enumerate("ABCDE"):
                    coef=model[a+"_coef"]
                    lut=dict(zip([columns[i] for i in model[a+"_cols"]],coef[1:],strict=True))
                    for i in test:
                        x=pred[i];f=feat[x["u"],x["j"]]
                        z=coef[0]+sum(lut.get(key,0.)*v for c in f[:num+1] for key,v in c.items())
                        delta=abs(float(np.clip(expit(z),1e-6,1-1e-6))-x[a])
                        stats["max_refit_delta"]=max(stats["max_refit_delta"],delta)
                        stats["checks"]+=1
                aud.append(dict(month=mon,k=k,g=g,fit=len(fit),test=len(test)))
    assert stats["max_refit_delta"]<1e-11 and stats["checks"]==len(pred)*5
    ll={}
    for arm in ARMS:
        per=defaultdict(list)
        for x in pred:
            per[x["u"]].append(-math.log(x[arm] if x["y"] else 1-x[arm]))
        ll[arm]=sum(sum(a)/len(a) for a in per.values())/128
        assert abs(ll[arm]-read(run/"summary.json")["groups"][arm]["ll"])<1e-12
    lines(out/"cells.jsonl",aud)
    lines(out/"teacher_batches.jsonl",candidate)
    print(dict(stats),flush=True)
    return dict(ok=True,n=len(pred),users=len(ids),months=5,stats=stats,batch_cards=sha(out/"teacher_batches.jsonl"),
                ll=ll,api=0,gpu=0,train_7b_steps=0,run=str(run),tested=sha(run/"status.json"))

def main():
    import contextlib
    run=OUT/sys.argv[1]; out=OUT/sys.argv[2]
    out.mkdir()
    shutil.copy2(Path(__file__),out/"verify.py")
    try:
        with (out/"run.log").open("x",encoding="utf8") as stream,contextlib.redirect_stdout(stream):
            save(out/"verified.json",replay_check(run,out))
    except BaseException:
        save(out/"failed.json",dict(error=traceback.format_exc()))
        raise
if __name__=="__main__":main()
