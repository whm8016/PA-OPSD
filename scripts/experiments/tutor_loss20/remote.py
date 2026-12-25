"""Single-device transport using project upload, UUID guards, no-window processes."""
import ctypes
import inspect
import datetime
import os, re, subprocess, sys, time
from . import R, O, DK, BASE, hidden, dump, read, rows, sha, PORT, UUID
from ..skill_evolution.transfer import call, opts, host
from ..study_cards.math_teacher import ship
from ..opd_evolution_research.adaptive.bridge import frozen
from ..dk_teacher128.remote import parent
from ..opd_evolution_research.adaptive.panel import line

LANES={"c":"feedback","d":"harness","m":"cemask","e":"evolve","t":"transfer","p":"prune","o":"order",
       "v":"critic","a":"admission","w":"rewrite","z":"word"}

def allowed_root(where):
    names={R.name, *("tutor_"+name+"20_20261220_r1" for name in LANES.values())}
    return where.name in names and where.resolve().parent==O.resolve()

def bind(where=R):
    hidden()
    if PORT==21647:
        ref=read(O/"teacher_clean_20261219_r1/access01.json")
    else:
        from . import NEXT
        x=read(NEXT/"handoff_21592.json")
        assert PORT==21592 and x["port"]==PORT and x["uuid"]==UUID
        assert all(x[k] for k in ("ready","can_handoff","verified","returned","gpu_idle","queue_empty"))
        assert not x["more_dk_gpu_jobs"] and not x["queued"] and not x["released"]
        assert x["verified_artifacts"]==read(NEXT/"formal_pair.json")
        ref=next(r for r in rows(NEXT/"access.jsonl") if int(r["port"])==PORT)
    assert host==ref["host"] and int(ref["port"])==PORT and UUID==ref["uuid"]
    assert allowed_root(where)
    strict=opts+(["-o","HostKeyAlias=[gpu.example.invalid]:21592"] if PORT==21647 else [])
    ship.host=host
    ship.ssh=lambda cmd:call("ssh",*strict,"-p",str(PORT),host,cmd)
    ship.scp=lambda a,b:call("scp",*strict,"-q","-P",str(PORT),str(a),str(b))
    ship.identity=lambda:('set -eu; umask 077; test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = '+UUID+"; ")
    ship.WHERE="opsd-bupt/runs/"+where.name
    # NFS home is shared, reserve this device only. No change to historical ship.
    if not getattr(ship, "_scoped20",False):
        source=inspect.getsource(ship.launch)
        assert source.count(".math_teacher_1218.lock")==1
        source=source.replace(".math_teacher_1218.lock",".math_teacher_1218_"+UUID+".lock")
        exec(compile(source,"<device_only_launch>","exec"),vars(ship))
        ship._scoped20=True
    return ship

def now():return datetime.datetime.now().astimezone().isoformat()
def queue():
    s=ship.ssh(ship.identity()+"""nvidia-smi --query-compute-apps=pid --format=csv,noheader
if command -v squeue >/dev/null;then squeue -h -u "$(whoami)" -o '%i';fi
if command -v atq >/dev/null;then atq;fi
ps -u "$(whoami)" -o pid=,comm= | awk '$2 ~ /python|torchrun|accelerate|vllm|tmux|screen|nohup|queue|watch|sleep|flock/ {print $1,$2}'
flock -n "$HOME/opsd-bupt/experiment-"""+UUID+""".lock" true || echo locked
flock -n "$HOME/opsd-bupt/runs/.math_teacher_1218_"""+UUID+""".lock" true || echo locked""")
    line(R/"queue.jsonl",dict(time=now(),port=PORT,tasks=s))
    return s.strip()

def access(tag):
    s=bind()
    assert re.fullmatch("access[0-9]+",tag)
    p=R/tag
    p.mkdir()
    info=s.ssh(s.identity()+"""hostname; date -Is; nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,memory.free,utilization.gpu --format=csv
df -h "$HOME"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv
"""+s.PY+" --version")
    print(info)
    busy=queue()
    print("queue",busy)
    base=frozen()["base"]
    cfg=read(DK/"joint01/payload/bind.json")
    assert cfg["parent"]==BASE
    sig=s.ssh(s.identity()+f"mkdir -p {s.WHERE}; cd {s.MODEL}; sha256sum "+" ".join(sorted(base))+f"; cd {parent}; sha256sum adapter_model.safetensors adapter_config.json")
    actual={f:h for h,f in [x.split() for x in sig.splitlines()]}
    assert actual=={**base,"adapter_model.safetensors":BASE,"adapter_config.json":"3a2ecd27bc4f58d4a9e71a4aaaae5e3542f91310bac7f773ac99136c5e9764f6"}
    meta=dict(host=host,port=PORT,uuid=UUID,console=bool(ctypes.windll.kernel32.GetConsoleWindow()),
              flags=subprocess.CREATE_NO_WINDOW,time=now(),torch_path=s.PY,info=info,queue=busy,files=actual)
    dump(p/"access.json",meta)
    check=host+":"+s.WHERE+"/"+tag+".json"
    s.scp(p/"access.json",check)
    s.scp(check,p/"echo.json")
    assert sha(p/"access.json")==sha(p/"echo.json") and not meta["console"]
    dump(p/"verified.json",dict(sha=sha(p/"access.json"),roundtrip=True,queue=busy))
    print("verified",meta["flags"],len(actual))
if __name__=="__main__":
    if sys.argv[1]=="check":access(sys.argv[2])
    elif sys.argv[1]=="idle":
        bind()
        print(ship.ssh(ship.identity()+"date -Is; nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv"),queue())
