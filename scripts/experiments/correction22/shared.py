"""Join the project's existing GPU queue for forward-only study checks. Do not alter the active shared transport."""
import ctypes,inspect,re,sys,subprocess
from pathlib import Path
from . import R,SRC,ACCESS,PORT,UUID,read,dump,sha,hidden,transport
from ..skill_evolution import transfer
from ..study_cards.math_teacher import ship
# Capture the unmodified wait_card implementation before remote.bind scopes the immediate-mode lock.
# The original already acquires both per-device locks when wait_card is supplied.
from ..study_cards.math_teacher.ship import launch as queue_launch

TYPES={"experience":"experience","relation":"probe","revisit":"revisit",
       "fallback":"demo_measure","mathcheck":"math_replay"}


def validate(name,cfg,uuid):
    match=re.fullmatch(r"(experience|relation|revisit|fallback|mathcheck)_(smoke|fit)[0-9]+",name)
    assert match and cfg["arm"]==TYPES[match[1]] and cfg["uuid"]==uuid
    assert cfg["smoke"]==(match[2]=="smoke")
    assert re.fullmatch(r"GPU-[0-9a-f-]{36}",uuid)


def command(s,parent,uuid):
    # No inner flock. The standard wrapper already owns per-card, per-experiment and global locks.
    assert re.fullmatch(r"GPU-[0-9a-f-]{36}",uuid)
    return f"env OPSD_EXPECTED_CARD={uuid} {s.PY} -B -u gpu.py {s.MODEL} {parent}"


def source(remote):
    assert ship.WHERE=="opsd-bupt/runs/"+R.name
    assert Path(inspect.getsourcefile(queue_launch)).resolve()==Path(ship.__file__).resolve()
    code=inspect.getsource(queue_launch)
    assert "wait_card" in code and "flock -w 14400 8" in code and "flock -w 120 7" in code
    assert code.count(".math_teacher_1218.lock")==1
    assert "exec 9>" in code and "exec 8>" in code
    assert "query-compute-apps" in code and "memory.free" in code and "AUTO_POWEROFF=0" in code
    assert "CREATE_NO_WINDOW" in inspect.getsource(transfer.call)
    return {str(p):sha(p) for p in [Path(__file__),SRC/"start.py",SRC/"launch.py",Path(ship.__file__),
             Path(transfer.__file__),Path(remote.__file__),SRC/"__init__.py",R/ACCESS/"access.json"]}


def check_script(body,uuid):
    assert body.count(".math_teacher_1218_"+uuid+".lock")==1
    assert body.count("experiment-"+uuid+".lock")==1 and body.count(".math_teacher_1218.lock")==1
    tokens=["flock -w 14400 8","flock -w 120 7","query-gpu=uuid","memory.free",
            "flock -n 9","query-compute-apps=pid","timeout -k 30s","env OPSD_EXPECTED_CARD="+uuid]
    offsets=[body.index(k) for k in tokens]
    assert offsets==sorted(offsets) and body.count("flock ")==3 and "AUTO_POWEROFF=0" in body


def preflight(tag):
    hidden()
    assert PORT==21592 and re.fullmatch("line[0-9]+",tag)
    d=R/tag
    d.mkdir()
    remote,_=transport()
    s=remote.bind(R)
    files=source(remote)
    assert s is ship and ship.launch is not queue_launch
    cfg=read(R/ACCESS/"verified.json")
    assert cfg["roundtrip"] and cfg["sha"]==sha(R/ACCESS/"access.json")==sha(R/ACCESS/"echo.json")
    assert read(R/ACCESS/"access.json")["port"]==PORT and read(R/ACCESS/"access.json")["uuid"]==UUID
    live=s.ssh(s.identity()+f'test -d "{s.WHERE}"; date -Is; nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv')
    assert UUID in live
    dest=s.host+":"+s.WHERE+"/"+tag+".json"
    msg=dict(uuid=UUID,port=PORT,at=remote.now(),console=bool(ctypes.windll.kernel32.GetConsoleWindow()),
             flags=subprocess.CREATE_NO_WINDOW)
    assert not msg["console"]
    dump(d/"probe.json",msg)
    s.ssh(s.identity()+f'test ! -e "{s.WHERE}/{tag}.json"')
    s.scp(d/"probe.json",dest)
    s.scp(dest,d/"echo.json")
    assert sha(d/"probe.json")==sha(d/"echo.json")
    dump(d/"verified.json",dict(files=files,uuid=UUID,port=PORT,roundtrip=True,console=False,
        at=remote.now(),live=live,echo=sha(d/"echo.json"),queue=remote.queue(),gpu_steps=0,api=0))
    print("hidden",msg["flags"],"roundtrip",True,"verified",PORT,flush=True)


def submit(job,limit,remote,s,tag):
    hidden()
    assert s is ship and PORT==21592 and re.fullmatch("line[0-9]+",tag)
    p=job/"payload"
    v=read(R/tag/"verified.json")
    assert v["files"]==source(remote) and v["port"]==PORT and v["uuid"]==UUID and v["roundtrip"] and not v["console"]
    assert sha(R/tag/"probe.json")==sha(R/tag/"echo.json")==v["echo"]
    cfg=read(p/"bind.json")
    validate(job.name,cfg,UUID)
    assert job.parent==R and (p/"gpu.py").is_file() and not (job/"send.tgz").exists()
    assert cfg["plan"]==sha(R/"plan.json") and all(sha(p/n)==value for n,value in cfg["sha"].items())
    assert not (p/"launch.sh").exists() and not (job/"launched.json").exists()
    live=s.ssh(s.identity()+"date -Is; nvidia-smi --query-gpu=uuid,driver_version,memory.free --format=csv")
    assert UUID in live
    waiting=remote.queue()
    proof=dict(port=PORT,uuid=UUID,live=live,at=remote.now(),controller=sha(Path(__file__)),transport=sha(Path(ship.__file__)),
          access=sha(R/ACCESS/"access.json"),preflight=sha(R/tag/"verified.json"),wait_card=True,queue=waiting)
    dump(job/"device.json",proof)
    cmd=command(s,remote.parent,UUID)
    dest=queue_launch(job,p,cmd,limit,wait_card=UUID)
    assert dest==s.WHERE+"/"+job.name and read(job/"launched.json")["remote"]==dest
    check_script((p/"launch.sh").read_text("utf8"),UUID)
    print("in the standard UUID queue",remote.now(),job.name,flush=True)


if __name__=="__main__":
    preflight(sys.argv[1])
