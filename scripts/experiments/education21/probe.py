"""Local verification and staging only. The caller runs the verified remote payload."""
import json, re, shutil
from pathlib import Path
from datetime import datetime
from zipfile import ZipFile
from ..tutor_evolve20 import PINS, PIN, DK, D, ANCHOR, CSV, BUNDLE, BASE, read, rows, dump, lines, sha
from ..tutor_evolve20.lesson import encode, prompt, template, engine
from ..tutor_evolve20.__main__ import check_payload
from .records import EXPECTED, PANEL, TABLE, OUT, TRAIN
from ..study_cards.classifier_content import unpack

SRC=Path(__file__).parent
GPU=SRC.parent/"tutor_admission20/gpu.py"
OBS=D/"observed02/labels.jsonl"
DRAFT=DK/"draft01/result/draft.jsonl"
FIT=BUNDLE/"fit.jsonl"
GUARD={**EXPECTED,**{p:PINS[p] for p in (ANCHOR,BUNDLE/"code.zip",PIN,FIT,DRAFT,CSV/"observed.psv")},
    OBS:"3ef71fa158dd67a0112ec903a1cba30db77206e893232a05f40354d8109532f0",
    GPU:"7f8f8b1375af94f6742a74623e0a5b496667e61c130bb8632b98c2a094751c95"}
ARMS=["public","generic","lesson"]
INTRO="\n备课小提醒\n"
GENERIC=INTRO+"请仔细阅读题目的意思，明确已知条件和要求。再用简洁的提问引导学生思考。让学生先试。"
BASELINE="\n可以只讲当前题。若回顾过去，只说记录可证实的题意，不报编号，不猜当时的解法。"
GROUPS={
    "division":(r"余数|商.{1,5}余","被除数等于除数乘商再加余数。先分清所求，提醒余数必须小于除数。"),
    "altitude":(r"平行四边形.*(?:面积|垂直)|面积.*平行四边形","平行四边形的底和高要对应，不能直接乘邻边。看不清图就请学生指出垂线。"),
    "diagram":(r"帐篷|格子|规律排列|方向走","先核对图中的起点或位置和题目给的限制。看不清图就让学生指给你。最后请他自己验证。"),
}

def topic(body):
    matches=[g for g,(pat,_) in GROUPS.items() if re.search(pat,body.replace("$",""))]
    return matches[0] if len(matches)==1 else None

def scrub(t):
    s=re.sub(r"(?m)^\[\d+\]\n","",t)
    s=re.sub(r"question_\d+-image_\d+","【图】",s)
    assert not re.search(r"\[\d+\]|question_\d+|image_\d+",s)
    return s

def current(x):
    return x[1]["content"].split("\n学情记录\n")[0].split("\n",1)[1]

def render(msg,history):
    head,tail=msg[1]["content"].split("\n学情记录\n")
    raw,foot=tail.split("\n预测诊断：")
    q=current(msg)
    now=datetime.fromisoformat(q.rsplit("时间: ",1)[1].splitlines()[0])
    card=json.loads(raw)
    for s in card["可引用历史"]:
        assert s in history and s.splitlines()[0]!=q.splitlines()[0]
        assert datetime.fromisoformat(s.rsplit("时间: ",1)[1].splitlines()[0])<now
    card["可引用历史"]=[scrub(s) for s in card["可引用历史"]]
    content=scrub(head)+"\n学情记录\n"+json.dumps(card,ensure_ascii=False)+"\n预测诊断："+foot+BASELINE
    assert not re.search(r"\[\d+\]|question_\d+|image_\d+",content)
    return [msg[0],dict(role="user",content=content)]

def distinct(x,y):
    return all(x[key]!=y[key] for key in ["id","q","cluster","static","template"])

def draft_source():
    for p,h in GUARD.items(): assert sha(p)==h,p
    fit=read(PANEL)["fit"]
    corpus={x["sample_id"]:x for x in rows(TRAIN)}
    assert len(set(fit))==128 and len(corpus)==420 and set(fit)<=set(corpus)
    table={x["question_id"]:x["cluster"] for x in rows(TABLE)}
    pool=[]
    for i,(x,a,b,sid) in enumerate(zip(rows(FIT),rows(OBS),rows(DRAFT),fit,strict=True)):
        assert i==a["index"] and x["id"]==a["id"]==b["id"]==sid
        msg=x["public"]
        assert prompt(msg)==b["prompt"] and engine().decode(b["tokens"],skip_special_tokens=True)==b["content"]
        q=a["q"]
        cur,history=unpack(corpus[sid])
        assert current(msg)==cur and cur.startswith("["+q+"]\n")
        body=cur.split("\n知识点:")[0].split("\n",1)[1].split("\nA:")[0]
        key=topic(body)
        bad=a["label"]=="wrong"
        if bad:
            assert a["anchor"]["phrase"] in b["content"]
        pool.append(dict(i=i,id=sid,q=q,cluster=a["cluster"],static=table[q],template=template(scrub(body)),
            group=key,chats=render(msg,history),bad=bad,evidence=a["evidence"],
            phrase=a["anchor"]["phrase"] if bad else None))
    assert len(pool)==128 and sum(x["bad"] for x in pool)==37
    return pool

def witness(x,pool):
    if x["group"] is None:return []
    accepted=[]
    for y in pool:
        if (y["group"]==x["group"] and y["bad"] and distinct(x,y)
            and all(distinct(z,y) for z in accepted)):
            accepted.append(y)
    return accepted

def assemble(pool):
    manifest=[];jobs=[];training=[]
    # The leading line break merges with the full stop at the end of BASELINE.
    assert len(encode(BASELINE+GENERIC))-len(encode(BASELINE))==32
    for x in pool:
        active=witness(x,pool)
        suffix={k:"" for k in ARMS}
        if len(active)>=2:
            suffix.update(generic=GENERIC,lesson=INTRO+GROUPS[x["group"]][1])
        pub=x["chats"]
        chats={k:[pub[0],dict(role="user",content=pub[1]["content"]+text)] for k,text in suffix.items()}
        ps={k:prompt(chat) for k,chat in chats.items()}
        a,b,c=ps.values()
        assert (a==b==c) if not suffix["lesson"] else (len(a)+32==len(b)==len(c) and b!=c)
        manifest.append({k:x[k] for k in ["i","id","q","cluster","group"]}|
            dict(active=bool(suffix["lesson"]),sources=[y["i"] for y in active]))
        training.append(dict(sample_id=x["id"],teacher=chats,teacher_text=suffix["lesson"],generic_text=suffix["generic"]))
        jobs.append(dict(i=x["i"],id=x["id"],batch=x["i"]//12,chats=chats,prompts=ps))
    for pos in range(0,len(jobs),12):
        batch=jobs[pos:pos+12]
        w=max(len(q) for x in batch for q in x["prompts"].values())
        for x in batch:x["width"]=w
    return manifest,jobs,training

def device():
    s=GPU.read_text(encoding="utf8")
    for old,new,n in [("(3, 12)","(8, 12)",2),("else 147","else 128",1),("len(a) + 38","len(a) + 32",1)]:
        assert s.count(old)==n
        s=s.replace(old,new)
    compile(s,"gpu.py","exec")
    return s

def contract():
    return {k:sha(SRC/k) for k in ("probe.py","PLAN.md","records.py")}

def package(job,smoke):
    assert __debug__
    job=Path(job)
    job.mkdir(parents=True,exist_ok=True)
    gate=None
    if not smoke:
        for f in sorted(job.parent.glob("*/verified.json"),reverse=True):
            v=read(f)
            if v.get("ok") and v.get("smoke") and v.get("code")==contract() and v.get("stage")=="math_probe":
                assert v["n"]==12 and sha(f.parent/"result/first.jsonl")==v["raw"]
                gate=dict(tag=f.parent.name,receipt=sha(f),raw=v["raw"])
                break
        assert gate,"Need verified 12-row smoke before 128."
    pool=draft_source()
    manifest,jobs,training=assemble(pool)
    for name,data in (("manifest",manifest),("pool",pool),("training",training)):
        lines(job/(name+".jsonl"),data)
    src=job/"source"
    src.mkdir()
    for name in contract():shutil.copyfile(SRC/name,src/name)
    p=job/"payload"
    p.mkdir()
    n=12 if smoke else 128
    lines(p/"jobs.jsonl",jobs[:n])
    (p/"gpu.py").write_text(device(),encoding="utf8")
    for f in (BUNDLE/"code.zip",PIN):shutil.copyfile(f,p/f.name)
    with ZipFile(p/"code.zip") as z:
        assert "scripts/experiments/action_distillation/provenance.py" in z.namelist()
    plan=dict(code=contract(),inputs={str(k):h for k,h in GUARD.items()},hashes={f.name:sha(f) for f in job.glob("*.jsonl")},
              n=n,active=sum(t["active"] for t in manifest[:n]),fit=128,dev=0,training_steps=0)
    dump(job/"plan.json",plan)
    cfg=dict(tag=job.name,n=n,arms=ARMS,stage="probe",smoke=bool(smoke),batch=12,limit=192,seed=42,
        steps=0,revision=read(PIN)["base_revision"],parent=BASE,student_sha=BASE,code=contract(),prereq=gate,
        plan=sha(job/"plan.json"),sha={f.name:sha(f) for f in p.iterdir()})
    dump(p/"bind.json",cfg)
    dump(job/"prepared.json",dict(cfg=cfg,bind=sha(p/"bind.json"),api=0,time=datetime.now().isoformat()))
    return cfg

def check_outputs(jobs,results,stops):
    assert len(jobs)==len(results) in (12,128)
    assert 151645 in stops and all(type(t)==int for t in stops)
    controls=0
    for x,y in zip(jobs,results,strict=True):
        assert all(x[k]==y[k] for k in ("id","i","width","batch"))
        assert list(y["outputs"])==ARMS
        for arm,z in y["outputs"].items():
            assert x["prompts"][arm]==z["prompt"]
            seq=z["tokens"]
            assert len(seq)<=192 and all(type(t)==int and 0<=t<152064 for t in seq)
            assert not any(t in stops for t in seq[:-1]) and (len(seq)==192 or seq[-1] in stops)
            assert engine().decode(seq,skip_special_tokens=True)==z["content"]
        if x["prompts"]["public"]==x["prompts"]["generic"]:
            a,b,c=y["outputs"].values()
            assert a==b==c
            controls+=1
    return controls

def verify(job):
    job=Path(job); p=job/"payload"; out=job/"result"
    prepared=read(job/"prepared.json")
    cfg=read(p/"bind.json")
    assert __debug__ and cfg==prepared["cfg"] and cfg["tag"]==job.name
    assert cfg["code"]==contract()=={f.name:sha(f) for f in (job/"source").iterdir()}
    assert prepared["bind"]==sha(p/"bind.json") and cfg["plan"]==sha(job/"plan.json")
    assert cfg["parent"]==cfg["student_sha"]==BASE and cfg["arms"]==ARMS
    check_payload(job,cfg)
    plan=read(job/"plan.json")
    assert all(sha(job/f)==h for f,h in plan["hashes"].items())
    n=cfg["n"]
    assert n==(12 if cfg["smoke"] else 128)
    assert (p/"gpu.py").read_text("utf8")==device()
    pool=draft_source()
    manifest,jobs,training=assemble(pool)
    assert pool==rows(job/"pool.jsonl") and manifest==rows(job/"manifest.jsonl") and training==rows(job/"training.jsonl")
    assert jobs[:n]==rows(p/"jobs.jsonl")
    if (job/"returned.json").exists():
        rec=read(job/"returned.json")
        assert rec["exit"]==0 and rec["archive"]==sha(job/"return.tar")
        assert all(sha(job/f)==h for f,h in rec["files"].items())
        assert all("result/"+f in rec["files"] for f in ("first.jsonl","done.json"))
    done=read(out/"done.json")
    assert done["api"]==done["steps"]==0 and done["params"]==392
    assert done["deterministic"] and done["warm"]==BASE and done["base"]==cfg["revision"] and done["files"]==9
    assert done["bind"]==prepared["bind"] and all(cfg[k]==done[k] for k in ("stage","smoke","arms","n","seed","steps"))
    assert done["responses"]==n*3 and done["batches"]==[12]*(n//12)+([8] if n%12 else [])
    results=rows(out/"first.jsonl")
    controls=check_outputs(jobs[:n],results,done["stops"])
    assert controls==done["repeats"]==done["controls"]==n-plan["active"]
    if not cfg["smoke"]:
        src=cfg["prereq"]
        origin=job.parent/src["tag"]
        assert sha(origin/"verified.json")==src["receipt"] and sha(origin/"result/first.jsonl")==src["raw"]
        assert rows(origin/"result/first.jsonl")==results[:12]
    receipt=dict(ok=True,code=contract(),stage="math_probe",smoke=cfg["smoke"],n=n,
        active=n-controls,controls=controls,steps=0,api=0,raw=sha(out/"first.jsonl"),done=sha(out/"done.json"),
        prepared=sha(job/"prepared.json"),empty={a:sum(not z["outputs"][a]["content"] for z in results) for a in ARMS})
    if not (job/"verified.json").exists():dump(job/"verified.json",receipt)
    assert receipt==read(job/"verified.json")
    return receipt
