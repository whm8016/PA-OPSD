"""Use the project's original CPU LoRA comparison on both true smoke steps and all three final student adapters."""
import math,re,sys
from itertools import combinations
from pathlib import Path
from . import R,SRC,BASE,ARMS,dump,read,rows,lines,sha,hidden
from ..tutor_harness20 import weights_review as old
from ..tutor_weights20.__main__ import settings
from .panel import get_plan


def distance(summary,a,b):
    key=a+"-"+b
    if key not in summary:key=b+"-"+a
    return summary[key]["effective_l2"]


def geometry(summary):
    # Use distances on alpha/r * B @ A. Do not average A and B independently.
    def sq(a,b):return distance(summary,a,b)**2
    norm={k:distance(summary,k,"parent") for k in ARMS}
    angles={}
    for a,b in combinations(("ce","kl","mix"),2):
        angles[a+"_"+b]=(norm[a]**2+norm[b]**2-sq(a,b))/(2*norm[a]*norm[b])
    assert all(-1-1e-9<=u<=1+1e-9 for u in angles.values())
    def bisector(point):
        z=.5*(sq(point,"ce")+sq(point,"kl"))-.25*sq("ce","kl")
        assert z>=-1e-9
        return math.sqrt(max(z,0))
    return dict(norm=norm,cosine=angles,gap=bisector("mix"),mean_update=bisector("parent"),
                relative_to_mix=bisector("mix")/norm["mix"])


def smoke_and_full(stage,plan,inputs):
    smoke=stage=="smoke"
    pair=R/("pairedtech02" if smoke else "pairedfit01")/"verified.json"
    cfg=read(pair)
    assert cfg["technical"]==smoke
    jobs={k:R/(k+"_"+stage+"02") for k in ("ce","kl","mix")}
    inputs.append(pair)
    starts=set()
    for k,folder in jobs.items():
        m=read(folder/"verified.json")
        ret=read(folder/"returned.json")
        assert m["key"]==k and m["smoke"]==smoke and m["unmodified_teacher"]==BASE
        assert sha(folder/"verified.json")==cfg["input"][k]
        assert m["fit"]==(4 if smoke else 128) and m["n"]==(4 if smoke else 140)
        assert ret["exit"]==0 and m["reloaded"] and m["teacher_gradients"]==0
        a=folder/"result/adapter"
        assert settings(a)==settings(old.PARENT)
        for file in ["result/adapter/adapter_config.json","result/adapter/adapter_model.safetensors","result/done.json","result/steps.jsonl"]:
            assert sha(folder/file)==ret["files"][file]
            inputs.append(folder/file)
        inputs.extend([folder/"returned.json",folder/"verified.json"])
        steps=rows(folder/"result/steps.jsonl")
        assert len(steps)==m["steps"]==(1 if smoke else 32)
        starts.add(m["start"])
        current=m["start"]
        for j,u in enumerate(steps):
            assert u["batch"]==j+1 and u["n"]==4 and u["seed"]==plan["seed"]+4*j
            assert current==u["before"]!=u["after"] and u["grad"]>0 and u["student_change"]>0
            assert u["lr"]==plan["lr"] and u["clip"]==1 and u["effective_tokens"]>0
            assert u["teacher_equal"] and u["teacher_gradients"]==0 and u["tensors_changed"]==392
            current=u["after"]
        if not smoke:
            assert m["first_exact_replication"]
            assert steps[0]==rows(R/(k+"_smoke02")/"result/steps.jsonl")[0]
    assert len(starts)==1
    detail,result=old.compare(jobs,smoke)
    assert len(detail)==6*196 and result["files"]["parent"]==BASE
    assert len({d["projection"] for d in detail})==196
    modules={s+"_proj" for s in ("q","k","v","o","up","gate","down")}
    for k in jobs:
        q=result["summary"][k+"-parent"]
        assert q["tensors_differing"]==392 and q["effective_differing"]==196
        samples=[d["projection"] for d in detail if d["base"]=="parent" and d["other"]==k]
        assert {d.split(".")[-1] for d in samples}==modules
        assert {int(re.search(r"layers\.(\d+)\.",d)[1]) for d in samples}==set(range(28))
    return detail,dict(**result,geometry=geometry(result["summary"]),first=starts.pop())


def run(tag):
    assert re.fullmatch("movement[0-9]+",tag)
    out=R/tag
    out.mkdir()
    plan=get_plan()
    inputs=[R/"plan.json",Path(__file__),Path(old.__file__),SRC.parent/"tutor_weights20/__main__.py",
            old.PARENT/"adapter_model.safetensors",old.PARENT/"adapter_config.json"]
    a,short=smoke_and_full("smoke",plan,inputs)
    b,full=smoke_and_full("fit",plan,inputs)
    assert short["first"]==full["first"] and len(a)==len(b)==1176
    lines(out/"projections.jsonl",a+b)
    dump(out/"verified.json",dict(source={str(p):sha(p) for p in inputs},short=short,full=full,
        rows=sha(out/"projections.jsonl"),dtype="float64",api=0,steps=0,forward=0,device="cpu"))
    print(short["geometry"],full["geometry"])


if __name__=="__main__":
    hidden()
    run(sys.argv[1])
