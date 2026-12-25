"""Hidden, resumable foreground coordinator. Each invocation has its own log."""
import importlib,sys,re,datetime,time,traceback,subprocess,os
from . import R, O, SRC, PORT, UUID, WITH_SCALE as MODES, hidden, read, dump, sha, rows
from .remote import bind,queue,now,parent,LANES
from .panel import package

def run_job(root,tag,limit=5400):
    access=R/("access01" if PORT==21647 else "access02")
    ok=read(access/"verified.json")
    assert ok["roundtrip"] and ok["sha"]==sha(access/"access.json")==sha(access/"echo.json")
    fp=read(access/"access.json")
    assert fp["port"]==PORT and fp["uuid"]==UUID
    assert re.fullmatch(r"[a-z0-9_]+",tag)
    ship=bind(root)
    job=root/tag
    p=job/"payload"
    assert p.is_dir() and (p/"gpu.py").is_file()
    if not (job/"launched.json").exists():
        assert not (job/"send.tgz").exists()
        assert not queue(), "GPU or queue in use"
        info=ship.ssh(ship.identity()+f"mkdir -p {ship.WHERE}; date -Is; nvidia-smi --query-gpu=uuid,driver_version,memory.free --format=csv")
        dump(job/"device.json",dict(port=PORT,uuid=UUID,live=info,access=sha(access/"access.json"),
             controller=sha(SRC/"batch.py"),transport=sha(SRC/"remote.py"),at=now()))
        cmd=f'flock -n -E 96 "$HOME/opsd-bupt/experiment-{UUID}.lock" {ship.PY} -B -u gpu.py {ship.MODEL} {parent}'
        receipt=ship.launch(job,p,cmd,limit)
        print("launch",now(),receipt)
    dest=read(job/"launched.json")["remote"]
    assert dest==ship.WHERE+"/"+tag and UUID in read(job/"launched.json")["command"]
    if not (job/"returned.json").exists():
        ship.collect(job,dest,limit)
    ret=read(job/"returned.json")
    assert ret["exit"]==0 and sha(job/"return.tar")==ret["archive"]
    assert all(sha(job/k)==v for k,v in ret["files"].items())
    print("returned",now(),dest)

def loss(tag):
    match=re.fullmatch(r"(b[0-9]+)_(smoke|fit)(\d+)",tag)
    assert match
    arm,mode,_=match.groups()
    assert arm in MODES
    smoke=mode=="smoke"
    job=R/tag
    if not smoke:
        from .verify import authorize
        authorize(arm)
    if not job.exists():package(job,arm,smoke)
    b=read(job/"payload/bind.json")
    assert b["key"]==arm and b["smoke"]==smoke and b["method"]==MODES[arm]
    assert b["plan"]==sha(R/"plan.json") and b["sha"]["learn.py"]==sha(SRC/"learn.py")
    assert all(sha(job/"payload"/k)==v for k,v in b["sha"].items())
    run_job(R,tag)
    from .verify import verify
    verify(job)

def other(arg):
    lane,tag,stage,size,*extra=arg.split(":")
    name=LANES[lane]
    assert re.fullmatch("[a-z0-9_]+",tag)
    assert stage in ("probe","matched","fit") and size in ("smoke","full") and len(extra)<=1
    root=O/("tutor_"+name+"20_20261220_r1")
    job=root/tag
    def invoke(*args):
        subprocess.run([sys.executable,"-B","-u","-X","utf8","-m","scripts.experiments.tutor_"+name+"20",*args],
                       check=True,creationflags=subprocess.CREATE_NO_WINDOW,stdin=subprocess.DEVNULL)
    if not job.exists():
        invoke("prepare",tag,stage,size,*(["--arm",extra[0]] if extra else []))
    p=job/"payload"
    b=read(p/"bind.json")
    assert b["smoke"]==(size=="smoke") and b.get("study",b.get("kind",b.get("stage")))==stage
    if stage=="matched":assert lane=="c" and b["stage"]=="probe" and b["steps"]==0
    if extra:assert b.get("treatment",b.get("arm"))==extra[0]
    assert sha(p/"bind.json")==read(job/"prepared.json")["bind"]
    assert all(sha(p/name)==h for name,h in b["sha"].items())
    run_job(root,tag)
    if not (job/"verified.json").exists():invoke("verify",tag)
    assert (job/"verified.json").exists()

def main():
    hidden()
    for arg in sys.argv[1:]:
        print("start",now(),arg)
        if arg=="handoff=access02":
            from . import NEXT
            from .remote import access
            assert PORT==21592
            until=time.monotonic()+9000
            while not read(NEXT/"handoff_21592.json")["ready"]:
                assert time.monotonic()<until
                time.sleep(10)
            x=read(NEXT/"handoff_21592.json")
            assert x["next"]=="tutor_feedback20" and x["available"] and not x["other_processes"]
            pair=read(NEXT/"formal_pair.json")
            assert pair==x["verified_artifacts"] and pair["matched"]
            for a,tag in pair["tags"].items():
                assert sha(NEXT/tag/"verified.json")==pair["sha"][a]
                ret=read(NEXT/tag/"returned.json")
                assert ret["exit"]==0 and sha(NEXT/tag/"return.tar")==ret["archive"]
                assert all(sha(NEXT/tag/k)==v for k,v in ret["files"].items())
            access("access02")
            assert not read(R/"access02/verified.json")["queue"]
            dump(R/"access02/handoff.json",x)
        elif arg.startswith("wait="):
            tags=arg[5:].split(",")
            for tag in tags:
                if ":" in tag:
                    lane,stage=tag.split(":")
                    assert re.fullmatch("[a-z0-9_]+",stage)
                    name=LANES[lane]
                    target=O/("tutor_"+name+"20_20261220_r1")/stage
                else:
                    assert re.fullmatch("b[0-9]+_(smoke|fit)[0-9]+",tag)
                    target=R/tag
                until=time.monotonic()+5400
                while not (target/"verified.json").exists():
                    assert time.monotonic()<until
                    if (target/"returned.json").exists():
                        assert read(target/"returned.json")["exit"]==0
                    time.sleep(6)
        elif re.fullmatch(r"b[5-8]_(smoke|fit)\d+",arg):
            from .extras import run
            run(arg)
        elif arg.startswith("b"):loss(arg)
        elif arg.startswith("r"):
            from .repeat import run
            run(arg)
        else:other(arg)
        print("passed",now(),arg)
if __name__=="__main__":main()
