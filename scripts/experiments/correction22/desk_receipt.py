"""Bind read-only local outputs and quantify differences across devices using the identical public data."""
from pathlib import Path
import statistics,sys,re
from . import R,SRC,read,rows,dump,sha,lines,hidden
from .desk import verify_files,label,stamp,versions
from .panel import get_plan
from .experience import COLS,DRAFT,from_snapshot


def local(d):
    c=verify_files(d,True)
    item=read(d/"review.json")
    ticket=read(d/"local_launch.json")
    v=read(d/"verified.json")
    done=read(d/"result/done.json")
    assert c["backend"]==item["backend"]=="local-cuda" and c["uuid"]==item["device"]==ticket["uuid"]
    assert ticket["hidden"] and ticket["host"]=="local" and not (d/"launched.json").exists()
    assert item["bind"]==ticket["hash"]==sha(d/"payload/bind.json")
    assert item["summary"]==sha(d/"verified.json") and item["return_receipt"]==sha(d/"returned.json")
    assert not read(d/"result/platform.json")["console"]
    assert read(d/"exit.json")["log"]==sha(d/"run.log")
    assert c["seed"]==42 and done["teacher"]==get_plan()["parent"]
    assert v["forward"]==(4 if c["smoke"] else 128) and v["steps"]==v["api"]==v["dev"]==v["fit"]==0
    assert done["deterministic"] and done["gradients"]==done["steps"]==0
    e=label(d.name)[0]
    module={"experience":"experience","probe":"probe","fallback":"fallback"}.get(e,"desk_check")
    assert item["validator"]==sha(SRC/(module+".py"))
    for name in c["sha"]:
        if not name.endswith(".jsonl"):continue
        people=rows(d/"payload"/name)
        if not c["smoke"]:
            assert [x["id"] for x in people]==get_plan()["fit"]
    return dict(protocol=e,verification=sha(d/"review.json"),technical=c["smoke"],forward=v["forward"],
        same_machine=c["uuid"],batch=c["batch"],peak=done["peak"],runtime=done.get("seconds",done.get("elapsed")),
        payload=item["bind"],log=sha(d/"run.log"),api=0,steps=0)


def take(v,w):
    assert (v["id"],v["prediction"],v["prompt"])==(w["id"],w["prediction"],w["prompt"])
    x=v["tokens"];y=w["tokens"]
    common=next((i for i,(a,b) in enumerate(zip(x,y)) if a!=b),min(len(x),len(y)))
    return dict(same=x==y,shared_tokens=common,prior_length=len(x),length=len(y),same_text=v["content"]==w["content"])


def generation(name,second):
    d=R/name
    v=read(d/"verified.json")
    src=read(R/"mining03/verified.json")
    assert v["source"]=="mining03" and v["prior"]==sha(DRAFT)
    assert src["active"]==src["planned"]==src["learners"]==128 and src["lengths_equal"] and src["exclusion_verified"]
    from_snapshot("mining03")
    pilot=R/name.replace("_fit","_smoke")
    pair=read(pilot/"replication.json")
    assert pair["same"] and pair["second_name"]==second and pair["second"]==sha(R/second/"verified.json")
    assert pair["first"]==sha(pilot/"verified.json")
    for k in COLS:
        assert sha(pilot/"result"/(k+".jsonl"))==sha(R/second/"result"/(k+".jsonl"))==pair["conditions"][k]
    tables={k:rows(d/"result"/(k+".jsonl")) for k in COLS}
    cross=[]
    old=rows(DRAFT)
    assert [t["id"] for t in old]==get_plan()["fit"]
    for i,(raw,u,g,l) in enumerate(zip(old,tables["public"],tables["generic"],tables["lesson"],strict=True)):
        assert u["id"]==g["id"]==l["id"]==raw["id"]
        assert u["prediction"]==g["prediction"]==l["prediction"]==raw["prediction"]
        assert len(g["prompt"])==len(l["prompt"])
        assert all(len(z["tokens"])<=192 for z in (u,g,l))
        cross.append(dict(i=i,**take(raw,u),lengths_equal=True,repeat=g["tokens"]==l["tokens"]))
    assert sum(t["same"] for t in cross)==v["public_same_as_previous"]
    return cross


def probe(name):
    from safetensors import safe_open
    import torch
    torch.set_num_threads(1)
    p=R/"probe_fit01"
    d=R/name
    refs=[]
    for j in (p,d):
        v=read(j/"verified.json")
        assert v["steps"]==v["api"]==0 and v["forward"]==128 and v["forward_logits"]==168
        assert sha(j/"pairs.jsonl")==v["pairs"]
        f=j/"result/decisions.safetensors"
        assert sha(f)==read(j/"returned.json")["files"]["result/decisions.safetensors"]
        refs.append(f)
    assert rows(p/"payload/probe.jsonl")==rows(d/"payload/probe.jsonl")
    same=[]
    with safe_open(refs[0],framework="pt",device="cpu") as a,safe_open(refs[1],framework="pt",device="cpu") as b:
        assert set(a.keys())==set(b.keys()) and len(a.keys())==168
        for old,new in zip(rows(p/"pairs.jsonl"),rows(d/"pairs.jsonl"),strict=True):
            assert all(old[k]==new[k] for k in ("i","test","qid","k","old","new"))
            for cond in ("public","teacher","feedback","generic"):
                key=f"{old['i']}_{old['test']}_{cond}"
                src=a.get_tensor(key);local=b.get_tensor(key)
                assert src.shape==local.shape==(152064,)
                assert src.isfinite().all() and local.isfinite().all()
                same.append(dict(i=old["i"],q=old["qid"],test=old["test"],condition=cond,
                    old=old[cond],new=new[cond],diff=new[cond]-old[cond],
                    equal=bool(torch.equal(src,local)),top=bool(src.argmax()==local.argmax()),
                    max_abs=float((src.float()-local.float()).abs().max()),
                    same_direction=(old[cond]>0)==(new[cond]>0)))
    return same

def run(tag,twin,*full):
    assert re.fullmatch(r"localproof\d+",tag)
    dest=R/tag
    dest.mkdir()
    study={}
    for name in full:
        k,short,_=label(name)
        assert not short and k not in study
        study[k]=name
    assert set(study)=={"experience","probe","mathcheck","relation","revisit","fallback"}
    assert label(twin)[:2]==("experience",True)
    jobs={name:local(R/name) for n in full for name in [n.replace("_fit","_smoke"),n]}
    assert twin not in jobs
    jobs[twin]=local(R/twin)
    assert len({v["same_machine"] for v in jobs.values()})==1
    assert len({read(R/j/"payload/bind.json")["sha"]["boot.py"] for j in jobs})==1
    people=generation(study["experience"],twin)
    check=probe(study["probe"])
    g=read(R/study["mathcheck"]/"verified.json")
    assert g["repeat_on_same_machine"]==128 and g["prior_attempts"]==16
    assert g["remote_comparison"]==sha(R/study["mathcheck"]/"device_gaps.jsonl")
    assert {read(R/study[t]/"verified.json")["local_reference"] for t in ("relation","revisit")}=={sha(R/study["probe"]/"verified.json")}
    lines(dest/"public.jsonl",people)
    lines(dest/"logits.jsonl",check)
    prior=dict(identical=sum(x["same"] for x in people),text=sum(x["same_text"] for x in people),
       repeat=sum(x["repeat"] for x in people),n=len(people),median_shared=statistics.median(x["shared_tokens"] for x in people))
    assert len(people)==128 and len(check)==168
    status={}
    for key in ("all","public","teacher","generic","feedback"):
        z=[x for x in check if key=="all" or x["condition"]==key]
        status[key]=dict(n=len(z),identical=sum(t["equal"] for t in z),same_top=sum(t["top"] for t in z),
            same_preference=sum(t["same_direction"] for t in z),max_gap=max(abs(t["diff"]) for t in z),
            max_bin_gap=max(t["max_abs"] for t in z),mean_gap=statistics.mean(abs(t["diff"]) for t in z))
    dump(dest/"verified.json",dict(machine="local-cuda",at=stamp(),base=versions(),jobs=jobs,study=study,
        people=prior,probe=status,compared_training=g["prior_attempts"],inside_training_tolerance=g["matched_prior"],
        program=sha(Path(__file__)),public=sha(dest/"public.jsonl"),scores=sha(dest/"logits.jsonl"),steps=0,api=0,forward=0))
    print(len(jobs),prior,status["all"])

if __name__=="__main__":
    hidden()
    run(*sys.argv[1:])
