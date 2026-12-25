"""Fix the sample IDs, model, public messages and primary contrasts before training."""
import math, json, shutil, sys, zipfile
from . import BASE,DK,P,DEV,FIT,BASELINE,MODES,R,SRC,read,rows,sha,dump
from ..dk_teacher128 import qid,load,card,header,PANEL,MATCH
from ..dk_teacher128.checks import check_train

def dry():
    assert sha(DK/"plan.json")=="626058f7b73300b3c91e01652465018b5a03402db867873867cbdeeeba38d033"
    p=read(DK/"plan.json")
    assert sha(PANEL)==p["panel"] and p["parent"]==BASE
    b=read(P/"bind.json")
    assert b["parent"]==BASE and b["arm"]=="joint" and b["sha"]=={
        "code.zip":"96fbf5f22f58e283a5bf548a74d67ee10787d9e5c5b5911250ccde732c363d7e",
        "dev.jsonl":"5ac382f5906b83d551c0e038fd10d2f3d3c80b30788237a106696a24546c449d",
        "fit.jsonl":"ac77f64176672b7b0a3d46a0bd4b9c6a80815cd0e00d2a7d968a6b6c3db91052",
        "gpu.py":"ff7129a96255012232203c471908ecb1569544684171661fa21df58c33737528",
        "learn.py":"1d0bd6e3d1503f10642f2431e05ea87a0b1f11e40fd73b06605d39486f643377"}
    assert all(sha(P/k)==v for k,v in b["sha"].items())
    with zipfile.ZipFile(P/"code.zip") as z:
        for n in ("action_distillation/train","study_cards/bridge_opd","study_cards/plan_a/train","study_cards/plan_a/warm","study_cards/content_opsd","study_cards/content_compare"):
            k="scripts/experiments/"+n+".py"
            assert z.read(k)==(SRC.parents[2]/k).read_bytes()
    fit,dev=rows(FIT),rows(DEV)
    orig,d=load()
    assert [x["id"] for x in fit]==read(PANEL)["fit"] and d==dev
    assert all(all(x[k]==y[k] for k in x) for x,y in zip(fit,orig,strict=True))
    assert all(set(x)=={"id","public","prediction","teacher","content"} for x in fit)
    assert all(set(x)=={"id","public","prediction"} for x in dev)
    assert sha(MATCH/"manifest.json")=="38621e9b2813a16ad89723948519c979c69026e6417cfff6aabdc37022da0736"
    assert sha(MATCH/"sft420.jsonl")==read(MATCH/"manifest.json")["hashes"]["sft420"]
    whole=rows(MATCH/"sft420.jsonl")
    assert len(whole)==420 and {x["id"] for x in fit}<={x["id"] for x in whole}
    assert not {x["id"].split("|")[0] for x in whole}&{x["id"].split("|")[0] for x in dev}
    assert not {qid(x) for x in whole}&{qid(x) for x in dev}
    for x in fit+dev:
        when=header(x).split("时间: ")[-1].splitlines()[0]
        assert all(h.split("时间: ")[-1].splitlines()[0]<when and h.splitlines()[0]!="["+qid(x)+"]" for h in card(x)["可引用历史"])
    assert len(fit)==128 and len(dev)==140
    for name,sm in (("smoke_joint01",True),("joint01",False)):
        job=DK/name
        assert read(job/"returned.json")["exit"]==0
        assert all(sha(job/f)==h for f,h in read(job/"returned.json")["files"].items())
        check_train(job,"joint",sm)
    plan=dict(root=str(R),reference=str(BASELINE),input=b["sha"],teacher=BASE,student=BASE,
              revision="a09a35458c702b33eeacc393d103063234e8bc28",
              seed=42,lr=5e-5,weight_decay=0,clip=1,batch=4,accumulation=1,steps=32,ce=.5,distillation=.5,methods=MODES,
              primary="B1 minus B0, paired official Content average of four components, 140 dev. Missing retained and bounded.",
              secondary=["B2 minus B1","B3 minus B1"],bootstrap="paired 92 question clusters, 20000 draws, percentile 95%, seed 42",
              measures="Post-training frozen diagnosis, citation and first-turn behavior. No private materials at inference.",
              full_training_pool=len(whole),fit_ids=[x["id"] for x in fit],dev_ids=[x["id"] for x in dev],
              train_questions=len(set(map(qid,fit))),dev_questions=len(set(map(qid,dev))),
              fit_sampling={"limit":192,"temperature":.8,"top_p":.95},deployment={"batch":12,"greedy":True,"cap":192},
              no_sealed=True,api_in_gpu=0,scope="Initial SFT420, 128 additional users in original training pool. No improvement claim over 3.191.")
    assert plan["train_questions"]==57 and plan["dev_questions"]==92
    if not (R/"plan.json").exists():dump(R/"plan.json",plan)
    assert read(R/"plan.json")==plan
    return plan

def package(job,arm,smoke):
    from . import WITH_SCALE
    cfg=dry()
    assert arm in WITH_SCALE
    p=job/"payload"
    p.mkdir(parents=True)
    for n in ("code.zip","dev.jsonl","fit.jsonl","gpu.py","learn.py"):
        shutil.copyfile(P/n,p/("original.py" if n=="learn.py" else n))
    shutil.copyfile(SRC/"learn.py",p/"learn.py")
    for f in p.glob("*.py"):compile(f.read_text("utf8"),f.name,"exec")
    supplement={}
    if arm=="b4":
        supplement=dict(supplement=sha(R/"预案.md"),vary="4x JS, all other inputs identical to b3")
    dump(p/"bind.json",dict(arm="joint",key=arm,method=WITH_SCALE[arm],smoke=smoke,**supplement,
       sha={x.name:sha(x) for x in p.iterdir()},parent=BASE,plan=sha(R/"plan.json")))
    return p
if __name__=="__main__":
    p=dry()
    print("Verified",p["train_questions"],p["dev_questions"],sha(R/"plan.json"))
