"""Reuse the signed no-window BUPT transport and the project-wide exclusive GPU lock."""
import os,sys,re,shutil,subprocess,ctypes,datetime,traceback,hashlib,json
from pathlib import Path
os.environ["TUTOR_CLAIMS_PORT"]="21647"
DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parents[3]))
from scripts.experiments.study_cards.math_teacher import access,ship
from scripts.experiments.tutor_repair.task import write,read,digest,rows
ROOT=Path("outputs/pa_opsd/error_followup_20261218_r1")
SRC=ROOT.parent/"grounded_opd_bupt_20261215_r1/uniform"
BUNDLE=ROOT.parent/"plan_bridge_20261216_r1/train.tgz"
WHERE="opsd-bupt/runs/"+ROOT.name
ship.WHERE=access.WHERE=WHERE
def now():return datetime.datetime.now().astimezone().isoformat()
def child(out,mode,pre,smoke):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    if mode=="access":
        write(out/"samples.json",dict(steps=0,api=0,people=[]))
        access.run(out)
        return
    if mode=="collect":
        dest=read(ROOT/pre/"launched.json")["remote"]
        assert dest==WHERE+"/"+pre
        ship.collect(out,dest,1800)
        return
    ready=read(ROOT/pre/"ready.json")
    assert ready["uuid"]==access.GPU and not ready["console"]
    if mode=="check":
        src=ROOT/pre
        assert read(src/"transport.json")["roundtrip"]
        assert ready["base"]=={k:v for v,k in (t.split() for t in (src/"base.sha").read_text("utf8").splitlines())}
        assert ready["base"]==read(ROOT.parent/"step_state_20261218_r1/preflight01/ready.json")["base"]
        dest=WHERE+"/"+out.name
        stamp=access.identity()
        print(access.ssh(stamp+"mkdir "+dest+"; nvidia-smi --query-gpu=name,memory.used --format=csv"))
        access.scp(str(out/"config.json"),access.host+":"+dest+"/echo.json")
        access.scp(access.host+":"+dest+"/echo.json",str(out/"echo.json"))
        assert digest(out/"config.json")==digest(out/"echo.json")
        write(out/"samples.json",dict(updates=0,api=0,people=[]))
        write(out/"ready.json",dict(ready,roundtrip=True,preflight=pre,source=digest(src/"ready.json"),launcher=digest(Path(__file__))))
        return
    assert ready["roundtrip"] and ready["launcher"]==digest(Path(__file__)) and read(ROOT/pre/"status.json")["status"]=="done"
    source=ROOT/"choices03"
    conf=read(source/"config.json")
    assert conf["plan"]==digest(ROOT/"两种帮助程度约定.md")
    assert conf["revision"]==digest(ROOT/"指令修订.md")
    assert all(conf["files"][k]==digest(source/k) for k in conf["files"])
    p=out/"payload";p.mkdir()
    for f in ("pilot_ask","pilot_hint","dev","dev_ask","dev_hint"):
        shutil.copyfile(source/(f+".jsonl"),p/(f+".jsonl"))
    shutil.copyfile(DIR/"teach_control.py",p/"teach_gpu.py")
    shutil.copyfile(BUNDLE,p/"old.tgz")
    shutil.copyfile(source/"samples.jsonl",out/"samples.jsonl")
    fixed=dict(files={f.name:digest(f) for f in p.iterdir()},plan=conf["plan"],base=ready["base"],
        adapter=digest(SRC/"adapter/adapter_model.safetensors"),cfg=digest(SRC/"adapter/adapter_config.json"),
        old=digest(SRC/"generate/responses.jsonl"),batch=4,limit=192,greedy=True,updates=0,api=0,seed=1218)
    fixed.update(prefix={"ask":"你能先说说，","hint":"先给你一个提示："},control=digest(ROOT/"动作控制约定.md"))
    if mode=="full":
        before=ROOT/smoke
        assert read(before/"verified.json")["pass"] and read(before/"payload/spec.json")["fixed"]==fixed
        for k in ("ask","hint"):shutil.copyfile(before/"result"/("dev_"+k+".jsonl"),p/("probe_"+k+".jsonl"))
    write(p/"spec.json",dict(mode=mode,fixed=fixed))
    cmd=access.PY+" -u teach_gpu.py "+access.MODEL
    limit=3600 if mode=="full" else 1800
    dest=ship.launch(out,p,cmd,limit)
    ship.collect(out,dest,limit)

def run(mode,name,pre="unused",smoke="unused"):
    assert mode in ("access","check","smoke","full","collect") and all(re.fullmatch("[a-z0-9_]+",k) for k in [name,pre,smoke])
    out=ROOT/name
    assert not os.path.lexists(out)
    dst=Path(os.environ["LOCALAPPDATA"])/"OPSD"/ROOT/name
    assert dst.resolve().drive.lower()=="c:"
    dst.mkdir(parents=True)
    env=dict(os.environ,OPSD_LINK=str(out.absolute()),OPSD_DEST=str(dst.absolute()))
    subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-Command",
        "$ErrorActionPreference='Stop'; New-Item -ItemType Junction -Path $env:OPSD_LINK -Target $env:OPSD_DEST | Out-Null"],
        creationflags=subprocess.CREATE_NO_WINDOW,env=env,check=True)
    assert out.is_junction() and out.samefile(dst)
    for s in (Path(__file__),Path(access.__file__),Path(ship.__file__)):shutil.copyfile(s,out/s.name)
    write(out/"status.json",dict(status="running",started=now()))
    write(out/"config.json",dict(mode=mode,pre=pre,smoke=smoke,port=21647,api=0,updates=0,worker=digest(Path(__file__))))
    with (out/"run.log").open("xb") as log:
        rc=subprocess.run([sys.executable,"-B","-X","utf8","-u",__file__,"child",mode,name,pre,smoke],
                 stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW).returncode
    write(out/"end.json",dict(status="done" if rc==0 else "failed",rc=rc,time=now()))
    (out/"end.json").replace(out/"status.json")
    print((out/"run.log").read_text("utf8",errors="replace")[-740:])
    return rc
if __name__=="__main__":
    assert __debug__
    if sys.argv[1]=="child":
        _,_,mode,name,pre,smoke=sys.argv
        child(ROOT/name,mode,pre,smoke)
    else:sys.exit(run(*sys.argv[1:]))
