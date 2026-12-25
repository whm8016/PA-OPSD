"""Verify this GPU's return archives and scheduled work before a desktop release reminder."""
import ctypes,sys,time,tarfile,hashlib
from .common import *
from ..tutor_loss20 import idle

def archives(port):
    logged={}
    for conf in R.glob("*/config.json"):
        z=read(conf)
        if not z.get("uuid") or z.get("port")!=port or "cmd" not in z:
            continue
        folder=conf.parent
        allocation=folder.with_name(folder.name.removesuffix("_gpu"))/"binding.json"
        if folder.name.endswith("_gpu") and allocation.exists():
            binding=read(allocation)
            stamp=R/binding["receipt"]/"verified.json"
            assert sha(stamp)==binding["hash"] and binding["port"]==read(stamp)["port"]==port
            assert z["uuid"]==binding["device"]==read(stamp)["current"]
        else:
            assert z["uuid"]==read(R/"access01/status.json")[str(port)]["device"]
        assert z["hidden"] and z["flags"]==0x08000000
        if folder.name=="v4cycle01e2_formal":
            assert (R/"firstfail01/verified.json").exists() and (R/"v4cycle02e2/verified.json").exists()
            assert (folder/"progress.log").read_text().strip().endswith("DONE 1")
            logged[folder.name]=dict(failed=True,recovered="v4cycle02e2",receipt=sha(R/"firstfail01/verified.json"))
            continue
        if (folder/"failure_recovery.json").exists():
            rec=read(folder/"failure_recovery.json")
            assert sha(R/rec["replacement"]/"verified.json")==rec["proof"] and rec["failed"]
            logged[folder.name]=rec
            continue
        receipt=read(folder/"transfer.json")
        assert receipt==dict(sha=sha(folder/"return.tgz"),port=port)
        assert (folder/"progress.log").read_text().strip().endswith("DONE 0")
        recovered={}
        with tarfile.open(folder/"return.tgz") as f:
            for item in f:
                if not item.isfile():continue
                name=folder/item.name
                assert name.resolve().is_relative_to((folder/"result").resolve())
                with f.extractfile(item) as h:
                    check=hashlib.file_digest(h,"sha256").hexdigest()
                assert check==sha(name)
                recovered[item.name]=check
        assert recovered
        logged[folder.name]=dict(archive=receipt,files=recovered)
    assert logged
    return logged

def run(out,port,resource=None):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    uuid=bind(port)
    if resource:
        from .finish_v4 import current,PORT
        assert port==PORT
        uuid=current(out,resource)
    assert port in (21592,21647)
    series="v4cycle02" if port==21592 else "acycle01"
    finished=read(R/series/"verified.json")["complete"]
    assert len(finished)>=3
    mixed=read(R/"mix01/plan.json")
    jobs=finished[1:]
    if mixed["port"]==port:
        assert (R/"mix01/verified.json").exists()
        jobs=jobs+["mix01"]
    for job in jobs:
        assert read(R/job/"verified.json")["train_receipt"]==read(R/(job+"_formal")/"verified.json")
    receipt=archives(port)
    assert not any(read(t)["port"]==port for t in R.glob("idle*/requested.json"))
    dump(out/"artifacts.json",dict(port=port,device=uuid,archives=receipt,jobs=jobs,source=sha(Path(__file__))))
    ssh,_=gpu.transit(port)
    cmd=f"""set -eu
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{uuid}"
nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid --format=csv,noheader
ps -u "$(id -un)" -o comm= | grep -E '^(python[0-9.]*|flock|accelerate|torchrun|sbatch|srun|sleep|nohup|tmux|queue|screen)$' || true
flock -n "$HOME/opsd-bupt/experiment-{uuid}.lock" true || echo locked
if command -v squeue >/dev/null; then squeue -h -u "$(id -un)" -o '%i %T' || echo check-scheduler; fi
if command -v atq >/dev/null; then atq || echo check-atq; fi"""
    logs=[]
    for j in range(2):
        logs.append(dict(at=time.time(),check=ssh(cmd).strip()))
        if not j:time.sleep(10)
    ok=all(len(u.splitlines())==1 and u.split(",")[0]==uuid and int(u.split(",")[1])<800 and int(u.split(",")[2])==0
           for u in (t["check"] for t in logs))
    dump(out/"status.json",dict(port=port,logs=logs,idle=ok,released=False))
    if ok:
        idle.PORT=port
        idle.notify(out)
    else:print("Busy or status unknown",logs,flush=True)
if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else None)
