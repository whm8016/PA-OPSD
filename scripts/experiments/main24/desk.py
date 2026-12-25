"""Run the archived recipes on one offline laptop GPU, only while free and on AC.

The immutable payload describes the originally queued BUPT recipe. Its separate desktop
binding overrides the device and loader. There is no SSH, API, or shut-down path here.
"""
import contextlib
import ctypes
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tarfile
import time

import psutil

from ..correction22 import desk as gpu
from . import HERE, R, TEACHER, dump, hidden, now, read, sha, verify_plan

DEVICE = "GPU-b4795b36-3033-58e6-9b8b-79690f707e22"
PIN = "ceaa2a026a082733834beb741d3ec1ab001add4475c6647dee8fe3b408a7acc3"
RULE = R / "本机执行补充.md"
BOOT = gpu.SRC / "desk_boot.py"
LOCK = r"Local\OPSD_correction22_single_local_card"
MINFREE = 6580


def ac():
    p = psutil.sensors_battery()
    return p is not None and p.power_plugged


@contextlib.contextmanager
def available(log, budget=11*3600):
    """Yield only after obtaining the existing per-device mutex; never preempt a worker."""
    kernel = ctypes.windll.kernel32
    kernel.CreateMutexW.restype = ctypes.c_void_p
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
    till = time.monotonic() + budget
    while time.monotonic() < till:
        mutex = kernel.CreateMutexW(None, True, LOCK)
        occupied = kernel.GetLastError() == 183
        assert mutex
        try:
            if not occupied and ac() and psutil.virtual_memory().available >= 9*2**30:
                card = gpu.architecture()
                assert card[0] == DEVICE
                if int(card[3]) >= MINFREE:
                    print("local device acquired", now(), card, flush=True)
                    yield card
                    return
        finally:
            if not occupied:
                kernel.ReleaseMutex(ctypes.c_void_p(mutex))
            kernel.CloseHandle(ctypes.c_void_p(mutex))
        with log.open("a",encoding="utf8") as stream:
            print(now(), "busy" if occupied else "power or memory", file=stream)
        time.sleep(32)
    raise TimeoutError("Local GPU unavailable")


def boot(train):
    assert sha(BOOT) == PIN
    text = BOOT.read_text("utf8")
    replacements = [
        ("correction22_20261220_r1", R.name),
        ('p/"bind.json"', 'Path("bind.json")'),
        ('forward_only=True', 'forward_only='+str(not train)),
        ('assert all(sha(basepath/n)==value for n,value in cfg["base_files"].items())',
         'from memory_local import verify_base, release_embedding\nverify_base(basepath, cfg, out)'),
        ('print("loaded",', 'release_embedding(base,net,torch,cfg,out)\nprint("loaded",'),
    ]
    if train:
        replacements.append(('base.config.use_cache=False',
            'base.config.use_cache=False\nbase.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})'))
    for before, after in replacements:
        assert before in text
        text = text.replace(before,after)
    return text


def entry(job, kind):
    if kind == "probe":
        from .probe import validate
        b = validate(job)
        return b, {"main.py": 'import boot,runpy\nrunpy.run_path("payload/probe_gpu.py",run_name="__main__")\n'}
    from .local_train import scripts
    return scripts(job,kind)


def compute_env():
    env = dict(os.environ, PYTHONUTF8="0", PYTHONIOENCODING="utf-8", PYTHONHASHSEED="0",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
        PYTHONPATH=str(gpu.torch_cache()))
    return {k:v for k,v in env.items() if "API_KEY" not in k and not k.upper().endswith("_TOKEN")}


def data(job, kind):
    b, files = entry(job,kind)
    train = kind in ("equal","feedback","local","control","experience")
    files["boot.py"] = boot(train)
    files["memory_local.py"] = (HERE/"memory_local.py").read_text("utf8")
    return b, files, train


def stat(model):
    t = model.stat()
    return [t.st_dev, t.st_ino, t.st_size,t.st_mtime_ns,t.st_ctime_ns]


def stage(job, kind, card):
    b, files, train = data(job,kind)
    for name, code in files.items():
        compile(code, name, "exec")
        with (job/name).open("x",encoding="utf8",newline="\n") as f:
            f.write(code)
    base = gpu.versions()
    stamps = {k:stat(gpu.MODEL/k) for k in base}
    cache = None
    for proof in sorted(R.glob("desk*/result/base.json")):
        v = read(proof)
        if (v["sha"] == base and v["stamps"] == stamps and v["full"] and
            v["path"] == str(gpu.MODEL.resolve()) and (proof.parents[1]/"result/platform.json").is_file()):
            cache = dict(path=str(proof), digest=sha(proof))
            break
    cfg = dict(b,backend="local-cuda", uuid=card[0], card=card[1], parent=TEACHER,
               local=kind, arm=b.get("arm",kind), train=train, seed=42, minfree=MINFREE,
               versions=gpu.VERSIONS,revision=read(gpu.PIN)["base_revision"],base_files=base,
               stamps=stamps,cache=cache,recipe=sha(job/"payload/bind.json"),controller=sha(__file__),
               policy=sha(RULE), local_code={n:sha(job/n) for n in files}, local_api=0)
    dump(job/"bind.json",cfg)
    return cfg


def verify_local(job, with_return=True):
    cfg = read(job/"bind.json")
    p = job/"payload"
    b = read(p/"bind.json")
    assert cfg["recipe"] == sha(p/"bind.json") and cfg["local_api"] == 0
    assert all(cfg[k]==v for k,v in b.items() if k!="uuid")
    assert cfg["backend"]=="local-cuda" and cfg["uuid"]==DEVICE and cfg["parent"]==TEACHER
    assert cfg["versions"]==gpu.VERSIONS and cfg["base_files"]==gpu.versions()
    assert cfg["policy"]==sha(RULE) and cfg["seed"]==42
    assert all(sha(job/k)==h for k,h in cfg["local_code"].items())
    assert all(sha(p/k)==h for k,h in b["sha"].items())
    if with_return:
        ret, sent = read(job/"returned.json"),read(job/"local_launch.json")
        assert sent["hash"]==sha(job/"bind.json") and sent["hidden"] and sent["uuid"]==DEVICE
        assert read(job/"exit.json")["exit"]==ret["exit"]==0 and ret["kind"]=="offline"
        assert read(job/"exit.json")["log"]==sha(job/"run.log")
        assert sha(job/"return.tar")==ret["archive"]
        assert ret["files"]=={f.relative_to(job).as_posix():sha(f) for f in (job/"result").rglob("*") if f.is_file()}
        a = read(job/"result/platform.json")
        assert a["src"]==sent["hash"] and a["device"][0]==DEVICE and a["api"]==0
        assert a["forward_only"]== (not cfg["train"]) and a["versions"]==cfg["versions"]
        assert read(job/"result/base.json")["sha"]==cfg["base_files"]
        memory=read(job/"result/embedding.json")
        assert memory["equal"] and memory["frozen"] and memory["dtype"]=="torch.bfloat16"
    return cfg


def launch(job):
    c=verify_local(job,False)
    assert c["controller"]==sha(__file__) and ac()
    assert not (job/"launched.json").exists()
    cmd=[str(gpu.LAP),"-B","-u","-X","utf8=0","main.py",str(Path.cwd())]
    with (job/"run.log").open("xb") as f:
        proc=sp.Popen(cmd,env=compute_env(),cwd=job,stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,
                      creationflags=sp.CREATE_NO_WINDOW|sp.BELOW_NORMAL_PRIORITY_CLASS)
        dump(job/"local_launch.json",dict(pid=proc.pid,command=cmd,host="local",at=now(),
            uuid=c["uuid"],hidden=True,hash=sha(job/"bind.json"),api=0))
        print(job.name,proc.pid,now(),flush=True)
        rc=proc.wait()
    dump(job/"exit.json",dict(exit=rc,at=now(),log=sha(job/"run.log")))
    assert rc==0,(rc,job.name)
    assert read(job/"result/done.json")
    files={f.relative_to(job).as_posix():sha(f) for f in (job/"result").rglob("*") if f.is_file()}
    arc=job/"return.tar"
    with tarfile.open(arc,"x") as z:
        for fn in sorted(files):
            z.add(job/fn,arcname=fn)
    dump(job/"returned.json",dict(files=files,exit=0,kind="offline",archive=sha(arc),at=now()))
    verify_local(job)


def dispatch(name):
    hidden()
    kind, phase, idx = re.fullmatch(r"desk([a-z]+)_(smoke|fit)([5-9]\d)", name).groups()
    smoke=phase=="smoke"
    verify_plan()
    if kind=="probe":
        from .probe import package,verify
        make=lambda job:package(job,smoke)
    else:
        from .local_train import package,verify
        make=lambda job:package(job,kind,smoke)
    if not smoke:
        short=R/("desk"+kind+"_smoke"+idx)
        verify(short)
        gate=verify_local(short)
    job=R/name
    assert not job.exists()
    make(job)
    with available(job/"wait.log") as card:
        c=stage(job,kind,card)
        if not smoke:
            assert all(gate[v]==c[v] for v in ("uuid","local","local_code","versions","seed","base_files","policy"))
            assert all(c["sha"][k]==h for k,h in gate["sha"].items() if k.endswith((".py",".zip")))
        launch(job)
    print(name,"verified",verify(job),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="start":
        names=sys.argv[2:]
        assert names and all(re.fullmatch(r"desk[a-z]+_(smoke|fit)[5-9]\d",k) for k in names)
        log=R/(time.strftime("%H%M%S")+"_"+names[0]+".log")
        with log.open("xb") as stream:
            process=sp.Popen([sys.executable,"-B","-u","-X","utf8","-m",__spec__.name,"run",*names],
                stdout=stream,stderr=sp.STDOUT,stdin=sp.DEVNULL,creationflags=sp.CREATE_NO_WINDOW,
                env=dict(os.environ,PYTHONHASHSEED="0",PYTHONUTF8="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"))
        dump(log.with_suffix(".start.json"),dict(pid=process.pid,args=names,source=sha(__file__),at=now()))
        print(process.pid,log)
    else:
        assert sys.argv[1]=="run"
        for name in sys.argv[2:]:
            dispatch(name)
