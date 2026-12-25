"""Wait locally for both prior GPU queues. No SSH until both are verified."""
import ctypes
import os
import sys
import subprocess
import time
from pathlib import Path
from .train import OLD, SRC, read, sha, dump, PIN
from ..history_retrieval420.live_gpu import host

LANES = {"21592":"EAB","21647":"HR"}
LAUNCH = SRC.parent/"harness_forward140/silent.py"


def finished(folder):
    p = folder/"exit.txt"
    if not p.is_file() or not p.read_text().strip():
        return False
    if p.read_text().strip()!="0":
        raise RuntimeError(f"Unverified stage {folder}")
    return True


def pending():
    wait = []
    for lane in sorted(OLD.glob("lane*/plan.json")):
        if not finished(lane.parent):
            wait.append(lane.parent.name)
        else:
            assert read(lane) == read(lane.parent/"verified.json")
    for name in ["laneCD01","laneEB01"]+[z+"_full01" for z in "ABCDE"]:
        if not finished(OLD/name):
            wait.append(name)
    for p in OLD.glob("natural*/launch.json"):
        if "natural_probe_dispatch" in read(p)["module"] and not (p.parent/"exit.txt").exists():
            wait.append(p.parent.name)
    return sorted(set(wait))


def verify_previous():
    old = read(OLD/"access02/config.json")
    assert host == old["host"] and set(map(str,old["ports"])) == set(LANES)
    done = {}
    for arm in "ABCDE":
        x=OLD/(arm+"_full01_gpu")
        v=read(x/"verified.json")
        assert v == read(OLD/(arm+"_full01/verified.json")) and v["arm"]==arm
        assert v["parent"]==PIN and (v["steps"],v["fit"],v["dev"])==(32,128,140)
        assert sha(x/"return.tgz")==read(x/"transfer.json")["sha"]
        assert v["sha"]==sha(x/"result/responses.jsonl") and v["adapter"]==sha(x/"result/adapter/adapter_model.safetensors")
        done[arm]=sha(x/"verified.json")
    return done


def tasks(arms):
    jobs = []
    for a in arms:
        jobs += [a+"_short01,short,"+a+",materials03",a+"_full01,full,"+a+",materials03,"+a+"_short01_gpu"]
    return jobs


def main(out,check):
    root=out.parent
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
    assert Path(sys.executable).name.lower()=="pythonw.exe" and os.environ["PYTHONHASHSEED"]=="0"
    receipt=read(root/check/"verified.json")
    assert finished(root/check) and receipt["gradient_tests"]==16
    files={p.name:sha(p) for p in SRC.glob("*.py")}
    assert files==receipt["sources"]
    dump(out/"plan.json",dict(parent=PIN,previous=str(OLD),lanes=LANES,files=files,
         commands={port:tasks(arms) for port,arms in LANES.items()},cap=735,launcher=sha(LAUNCH),check=check))
    def start(name, module, *args, block=True):
        if (root/"stop").exists():
            raise InterruptedError("stop requested")
        step=root/name
        step.mkdir()
        argv=[sys.executable,"-B","-X","utf8",str(LAUNCH),str(step),"scripts.experiments."+module,*args]
        with (out/(name+".log")).open("xb") as f:
            p=subprocess.Popen(argv,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        dump(out/(name+".json"),dict(pid=p.pid,arguments=argv,time=time.time()))
        print(time.time(), name,p.pid,flush=True)
        if block:
            assert p.wait()==0 and finished(step) and not read(step/"launch.json")["console"]
        return p
    last=None
    while True:
        if (root/"stop").exists(): raise InterruptedError("stop requested")
        wait=pending()
        if wait!=last: print(time.time(),"waiting", wait,flush=True)
        if not wait:
            time.sleep(20)
            if not pending(): break
        last=wait
        time.sleep(15)
    dump(out/"handoff.json",verify_previous())
    assert all(sha(SRC/k)==h for k,h in files.items())
    start("access01","raw_v4_420.access","auto",*LANES)
    state=read(root/"access01/status.json")
    for port in LANES:
        assert state[port]["connected"] and state[port]["device"]==read(OLD/"access02/status.json")[port]["device"]
    start("pin01","v4_opsd128.pin")
    assert not pending()
    lanes={port:start("lane"+port,"raw_opd128.queue","-",port,*tasks(arms),block=False)
           for port,arms in LANES.items()}
    judge=start("grade01","raw_opd128.score","queue",*(arm+"_full01" for arm in "EHARB"),block=False)
    while lanes:
        for port,proc in list(lanes.items()):
            if proc.poll() is None:continue
            if proc.returncode!=0:raise RuntimeError("GPU lane failed "+port)
            assert finished(root/("lane"+port))
            start("idle"+port,"raw_opd128.idle",port,"lane"+port,block=False)
            del lanes[port]
        if lanes:time.sleep(10)
    assert judge.wait()==0 and finished(root/"grade01")
    start("report01","raw_opd128.analyze","SABERH")
    dump(out/"verified.json",dict(report=sha(root/"report01/verified.json")))


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
