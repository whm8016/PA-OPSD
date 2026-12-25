"""A self-contained one-device replay for the five frozen protocols when the campus host is down.
The launcher has no SSH, training or remote evaluation code path. Use correction22.start."""
from pathlib import Path
import os,sys,ctypes,re,subprocess as sp,tarfile,shutil,hashlib,datetime
from . import R,SRC,P,BASE,read,rows,dump,sha,lines,hidden
from .panel import common,bind,get_plan

LAP=Path(".codex_tmp/twins-cu128-1217/Scripts/python.exe").resolve()
MODEL=Path("data/models/qwen2.5-7b-instruct-a09a354")
PRIOR=Path("outputs/pa_opsd/matched420_bupt_20261215_r1/sft420/adapter")
PIN=Path("outputs/pa_opsd/diagnosis_privilege_20261208_r3/data/base_verification.json")
RULE=R/"本机前向约定.md"
VERSIONS=dict(torch="2.7.0+cu128",transformers="4.57.1",peft="0.17.1",bitsandbytes="0.48.2",
              safetensors="0.8.0",accelerate="1.11.0")
ROUTES={"experience":"experience","probe":"probe","relation":"probe","revisit":"revisit","fallback":"demo_measure","mathcheck":"math_replay"}
LOADERS={"experience":"desk_generate","probe":"probe_gpu","relation":"probe_gpu",
         "revisit":"revisit_gpu","fallback":"fallback_gpu","mathcheck":"desk_mirror"}

def stamp():return datetime.datetime.now().astimezone().isoformat()

def label(tag):
    m=re.fullmatch(r"([a-z]+)_(smoke|fit)([5-9]\d)",tag)
    assert m and m[1] in ROUTES
    return m[1],m[2]=="smoke",m[3]

def architecture():
    hidden()
    info=sp.run(["nvidia-smi","--query-gpu=uuid,name,memory.total,memory.free","--format=csv,noheader,nounits"],
        stdout=sp.PIPE,stderr=sp.PIPE,timeout=30,check=True,creationflags=sp.CREATE_NO_WINDOW)
    data=info.stdout.decode().strip().split(", ")
    assert len(data)==4 and data[1]=="NVIDIA GeForce RTX 5060 Laptop GPU" and re.fullmatch(r"GPU-[0-9a-f-]{36}",data[0])
    return data

def versions():
    base=read(PIN)
    remote=read(R/"access02/access.json")["files"]
    assert base["base_revision"]==get_plan()["revision"]
    assert base["verified"]=={k:h for k,h in remote.items() if not k.startswith("adapter_")}
    assert sha(PRIOR/"adapter_model.safetensors")==BASE==remote["adapter_model.safetensors"]
    assert sha(PRIOR/"adapter_config.json")==remote["adapter_config.json"]
    assert sha(P/"code.zip")==get_plan()["source"]["code.zip"]
    return base["verified"]

def tasks(route,short,earlier):
    labels=[a+("_smoke02" if short else "_fit02") for a in ("mix","ce","kl")]
    if route=="experience":
        from .experience import from_snapshot,COLS
        src=from_snapshot("mining03")
        dest={}
        for k in COLS:
            raw=rows(src/(k+".jsonl"))
            dest[k]=[raw[i] for i in [0,2,6,9]] if short else raw
            assert dest[k]==rows(R/("experience_smoke03" if short else "experience_fit03")/"payload"/(k+".jsonl"))
        return dest,dict(source=src.name,origin=sha(src/"verified.json"))
    if route=="probe":
        from .probe import inputs
        return dict(probe=inputs(short)),{}
    if route=="relation":
        from .localmath import locked,make_table
        data,table=locked("relations01")
        assert (data,table)==make_table()
        batch=[data[i] for i in (0,7,18,50)] if short else data
        return dict(probe=batch),dict(source="relations01",snapshot=sha(R/"relations01/verified.json"))
    from .revisit import cases,PROTOCOL
    if route=="revisit":
        assert re.fullmatch(r"relation_fit[5-9]\d",earlier)
        inputs,models=cases(labels,short,earlier)
        return dict(inputs=inputs),dict(models=models,more=earlier,protocol=sha(PROTOCOL),
                           supplemental=sha(R/earlier/"verified.json"))
    _,models=cases(labels,short)
    if route=="fallback":
        from .fallback import pinned,SMOKE
        data,_=pinned("wrong01")
        inputs=[data[i] for i in SMOKE] if short else data
        tag="wrong01"
    else:
        from .replay_math import anchor
        assert route=="mathcheck"
        _,inputs=anchor("live01")
        if short:inputs=inputs[:4]
        tag="live01"
    return dict(inputs=inputs),dict(models=models,source=tag,pinned=sha(R/tag/"verified.json"))

def verify_files(job,guest=False):
    c=read(job/"payload/bind.json")
    assert c["backend"]=="local-cuda" and c["parent"]==BASE and c["plan"]==sha(R/"plan.json")
    assert c["base_files"]==versions() and c["controller"]==sha(Path(__file__)) and c["policy"]==sha(RULE)
    assert all(sha(job/"payload"/k)==v for k,v in c["sha"].items())
    if guest:
        ret=read(job/"returned.json")
        assert ret["exit"]==0 and ret["kind"]=="offline" and sha(job/"return.tar")==ret["archive"]
        assert ret["files"]=={p.relative_to(job).as_posix():sha(p) for p in (job/"result").rglob("*") if p.is_file()}
        assert read(job/"result/platform.json")["src"]==sha(job/"payload/bind.json")
    return c

def together(job,earlier):
    route,smoke,suffix=label(job.name)
    items,extra=tasks(route,smoke,earlier)
    assert all(len(ls)==(4 if smoke else 128) for ls in items.values())
    if not smoke:
        assert all([r["id"] for r in group]==get_plan()["fit"] for group in items.values())
    gpu=architecture()
    p=common(job)
    shutil.copyfile(SRC/"desk_boot.py",p/"boot.py")
    shutil.copyfile(SRC/(LOADERS[route]+".py"),p/"gpu.py")
    if route=="mathcheck":shutil.copyfile(SRC/"live_math_gpu.py",p/"live_math_gpu.py")
    if route in ("fallback","mathcheck"):shutil.copyfile(SRC/"revisit_gpu.py",p/"revisit_gpu.py")
    for k,z in items.items():lines(p/(k+".jsonl"),z)
    cfg=bind(p,arm=ROUTES[route],uuid=gpu[0],card=gpu[1],smoke=smoke,backend="local-cuda",
        revision=get_plan()["revision"],base_files=versions(),versions=VERSIONS,controller=sha(Path(__file__)),
        batch=4 if route=="experience" else 1,policy=sha(RULE),seed=42,minfree=6150,**extra)
    assert cfg==verify_files(job)
    if not smoke:
        short=R/(route+"_smoke"+suffix)
        v=read(short/"verified.json")
        old=verify_files(short,True)
        assert sha(short/"verified.json")==read(short/"review.json")["summary"]
        assert v["forward"]==4 and v["steps"]==v["api"]==0
        assert all(old[k]==cfg[k] for k in ("uuid","card","versions","controller","arm","parent","batch","policy"))
        assert all(old["sha"][k]==h for k,h in cfg["sha"].items() if k.endswith((".py",".zip")))
        if route=="experience":
            check=read(short/"replication.json")
            assert check["same"] and check["first"]==sha(short/"verified.json")
            twin=R/check["second_name"]
            verify_files(twin,True)
            assert check["second"]==sha(twin/"verified.json")
    return cfg

def torch_cache():
    if os.environ.get("OPS_LOCAL_PYTORCH"):
        d=Path(os.environ["OPS_LOCAL_PYTORCH"]).resolve()
    else:
        root=Path(os.environ["LOCALAPPDATA"])/"uv/cache/archive-v0"
        ds=[d for d in root.iterdir() if (d/"torch-2.7.0+cu128.dist-info").is_dir() and (d/"torch/lib/torch_cuda.dll").is_file()]
        assert len(ds)==1
        d=ds[0]
    assert (d/"torch/lib/torch_cuda.dll").stat().st_size>10**9 and LAP.is_file()
    return d

def run_child(job):
    c=verify_files(job)
    assert read(R/"localbase01/verified.json") and all((MODEL/n).is_file() for n in c["base_files"])
    assert architecture()[0]==c["uuid"]
    env=dict(os.environ,PYTHONUTF8="0",PYTHONIOENCODING="utf-8",PYTHONHASHSEED="0",
       HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="2",
       OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",CUBLAS_WORKSPACE_CONFIG=":4096:8",PYTHONPATH=str(torch_cache()))
    for k in list(env):
        if "API_KEY" in k or k.upper().endswith("_TOKEN"):env.pop(k)
    cmd=[str(LAP),"-B","-u","-X","utf8=0","payload/gpu.py",str(Path.cwd())]
    with (job/"run.log").open("xb") as f:
        proc=sp.Popen(cmd,env=env,cwd=job,stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,
            creationflags=sp.CREATE_NO_WINDOW|sp.BELOW_NORMAL_PRIORITY_CLASS)
        dump(job/"local_launch.json",dict(pid=proc.pid,command=cmd,host="local",at=stamp(),
            uuid=c["uuid"],hidden=True,hash=sha(job/"payload/bind.json"),api=0,steps=0))
        print(job.name,proc.pid,stamp(),flush=True)
        rc=proc.wait()
    dump(job/"exit.json",dict(exit=rc,at=stamp(),log=sha(job/"run.log")))
    assert rc==0,(rc,job.name)
    package_return(job)

def package_return(job):
    c=verify_files(job)
    assert read(job/"exit.json")["exit"]==0 and not (job/"launched.json").exists()
    out=job/"result"
    info=read(out/"platform.json");d=read(out/"done.json")
    assert info["device"][0]==c["uuid"] and info["steps"]==info["api"]==0 and info["forward_only"]
    assert d["teacher"]==BASE and d["gradients"]==d["steps"]==0 and d["deterministic"]
    files={f.relative_to(job).as_posix():sha(f) for f in out.rglob("*") if f.is_file()}
    arc=job/"return.tar"
    with tarfile.open(arc,"x") as z:
        for fn in sorted(files):z.add(job/fn,arcname=fn,recursive=False)
    with tarfile.open(arc,"r") as z:
        assert set(z.getnames())==set(files)
        assert all(hashlib.sha256(z.extractfile(k).read()).hexdigest()==v for k,v in files.items())
    dump(job/"returned.json",dict(kind="offline",source="local/"+job.name,exit=0,files=files,archive=sha(arc)))
    verify_files(job,True)

def verify(job):
    route,short,version=label(job.name)
    c=verify_files(job,True)
    items,extras=tasks(route,short,c.get("more"))
    assert c["arm"]==ROUTES[route] and c["smoke"]==short
    assert all(rows(job/"payload"/(k+".jsonl"))==ls for k,ls in items.items())
    assert all(c[k]==v for k,v in extras.items())
    if route=="experience":
        from .experience import validate
        validate(job)
    elif route=="probe":
        from .probe import verify as check
        check(job)
    elif route=="fallback":
        from .fallback import pinned,paths,verify as check
        data,pairs=pinned("wrong01")
        check(job,items["inputs"],{x["i"]:x for x in pairs},paths(c["models"],data,short))
    else:
        from . import desk_check
        desk_check.verify(job,route,c,items)
    v=read(job/"verified.json")
    assert v["fit"]==v["api"]==v["steps"]==v["dev"]==0 and v["forward"]==(4 if short else 128)
    dump(job/"review.json",dict(at=stamp(),summary=sha(job/"verified.json"),backend=c["backend"],device=c["uuid"],
       validator=sha(SRC/("desk_check.py" if route in ("relation","revisit","mathcheck") else route+".py")),
       bind=sha(job/"payload/bind.json"),return_receipt=sha(job/"returned.json")))
    print("verified",job.name,v["forward"],stamp(),flush=True)

def replicate(a,b):
    assert a!=b and label(a)[:2]==label(b)[:2]==("experience",True)
    first,second=R/a,R/b
    c,d=verify_files(first,True),verify_files(second,True)
    assert c==d
    match={}
    for key in ("public","generic","lesson"):
        f=first/"result"/(key+".jsonl");g=second/"result"/(key+".jsonl")
        assert len(rows(f))==4 and rows(f)==rows(g) and sha(f)==sha(g)
        match[key]=sha(f)
    dump(first/"replication.json",dict(first=sha(first/"verified.json"),second=sha(second/"verified.json"),
         second_name=b,same=True,n=4,conditions=match,api=0,steps=0))
    print("independent process replay passed",a,b,flush=True)

def preflight(tag):
    assert re.fullmatch("localtest[0-9]+",tag)
    d=R/tag
    d.mkdir()
    card=architecture()
    print("starting offline input checks",stamp(),card,flush=True)
    v=versions()
    preview={}
    for k in ("experience","probe","relation","mathcheck","fallback"):
        preview[k]={}
        for short in (True,False):
            work,data=tasks(k,short,None)
            assert all(len(a)==(4 if short else 128) for a in work.values())
            if not short:
                assert all([x["id"] for x in a]==get_plan()["fit"] for a in work.values())
            preview[k][str(short)]={name:len(ls) for name,ls in work.items()}
    from .revisit import cases
    for short in (True,False):
        inputs,_=cases([a+("_smoke02" if short else "_fit02") for a in ("mix","ce","kl")],short)
        assert len(inputs)==(4 if short else 128)
    for f in [SRC/"desk_boot.py",SRC/"desk_generate.py",SRC/"desk_check.py",SRC/"desk_mirror.py"]:
        compile(f.read_text("utf8"),str(f),"exec")
    dump(d/"verified.json",dict(at=stamp(),card=card,base=v,source=sha(Path(__file__)),inputs=preview,
        probe=sha(R/"probe.jsonl"),config=sha(R/"plan.json"),cache=str(torch_cache()),console=False,steps=0,api=0,forward=0))
    print("inputs ok",stamp(),flush=True)

def launch(tag,earlier=None):
    assert __debug__
    h=ctypes.windll.kernel32
    h.CreateMutexW.restype=ctypes.c_void_p
    h.CreateMutexW.argtypes=[ctypes.c_void_p,ctypes.c_bool,ctypes.c_wchar_p]
    mutex=h.CreateMutexW(None,True,"Local\\OPSD_correction22_single_local_card")
    assert mutex and h.GetLastError()!=183, "another local replay is running"
    try:
        label(tag)
        job=R/tag
        assert not job.exists()
        together(job,earlier)
        run_child(job)
        verify(job)
    finally:
        h.ReleaseMutex(ctypes.c_void_p(mutex))
        h.CloseHandle(ctypes.c_void_p(mutex))

if __name__=="__main__":
    hidden()
    task,*args=sys.argv[1:]
    if task=="run":launch(*args)
    elif task=="check":
        label(args[0])
        verify(R/args[0])
    elif task=="repeat":replicate(*args)
    elif task=="preflight":preflight(*args)
    else:raise ValueError(task)
