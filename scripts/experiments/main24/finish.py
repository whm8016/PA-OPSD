"""Close only a fully accounted-for BUPT run. Never power off or mark it released."""
import time
from . import PORT,UUID,R,dump,hidden,now,read,sha
from .verify import returned


def snapshot(ctl):
    s=ctl.ship
    gpu=s.ssh(s.identity()+
        "nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits").strip()
    card,used,load=map(str.strip,gpu.split(","))
    assert card==UUID
    processes=s.ssh(s.identity()+
        "nvidia-smi --query-compute-apps=pid --format=csv,noheader; "
        'for pid in $(ps -u "$(whoami)" -o pid=,comm= | awk \'$2~/python|flock|timeout|nohup/ {print $1}\'); do '
        'dir=$(readlink "/proc/$pid/cwd" || true); case "$dir" in "$HOME"/opsd-bupt/runs/*) echo "$pid $(basename "$dir")";; esac; done').strip()
    q=ctl.queue()
    return dict(at=now(),device=gpu,jobs=processes,queue=q,
                idle=not q and not processes and int(used)<800 and int(load)==0)


def finish(ctl,tag,interrupted=()):
    from ..tutor_loss20 import idle as alert
    hidden()
    d=R/tag
    d.mkdir()
    done={}
    pending=[]
    interruptions={}
    if interrupted:
        from . import rejoin
        assert tuple(interrupted)==rejoin.LOST and UUID==rejoin.GPU and PORT==rejoin.PORT
        assert rejoin.gate()["unavailable"]==list(interrupted)
        for name in interrupted:
            assert read(R/name/"device.json")["uuid"]!=UUID
            interruptions[name]=sha(R/name/"launched.json")
    for log in R.glob("*/launched.json"):
        job=log.parent
        assert read(log)["sha"]==sha(job/"send.tgz")
        if job.name in interruptions:
            continue
        if not (job/"verified.json").exists():
            pending.append(job.name)
            continue
        v=read(job/"verified.json")
        assert returned(job)==v["returned"]
        done[job.name]=sha(job/"verified.json")
    assert pending or done
    dump(d/"artifacts.json",dict(confirmed=done,pending=pending,interrupted_before_start=interruptions,
                                 port=PORT,uuid=UUID,released=False))
    if pending:
        print("Unreturned jobs. No idle notice.",pending)
        return
    a=snapshot(ctl)
    time.sleep(6)
    b=snapshot(ctl)
    idle=a["idle"] and b["idle"]
    dump(d/"verified.json",dict(at=now(),port=PORT,uuid=UUID,checks=[a,b],idle=idle,released=False))
    print(a,b,flush=True)
    if idle:
        alert.PORT=PORT
        alert.notify(d)
