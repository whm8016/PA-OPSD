"""Resume a local monitor after restart. Never submit a second copy of an existing GPU job."""
import ctypes
import sys
import time
from .common import *
from . import rounds, mixed, score_queue, measure
from ..history_retrieval420 import live_gpu as g

def robust_download(destination):
    # Only retry file downloads, never a state-changing remote command.
    transit=g.transit
    def safer(port):
        ssh,scp=transit(port)
        def download(src,dst):
            if not str(src).startswith(g.host+":"):
                return scp(src,dst)
            target=Path(dst)
            assert target.name=="return.tgz" and not target.exists()
            for j in range(5):
                temporary=destination/(target.parent.name+f".try{j+1}.tgz")
                try:
                    scp(src,temporary)
                    temporary.rename(target)
                    return
                except RuntimeError as e:
                    print("interrupted SCP",temporary.name,str(e),flush=True)
                    if j==4:raise
                    time.sleep(5*(j+1))
        return ssh,download
    g.transit=safer

def collect(port,job):
    path=R/job
    c=read(path/"config.json")
    assert c["port"]==port and c["uuid"]==g.device(port) and c["hidden"]
    if (path/"transfer.json").exists():
        assert read(path/"transfer.json")==dict(sha=sha(path/"return.tgz"),port=port)
        return path/"result"
    ssh,_=g.transit(port)
    status=ssh(f"""set -eu
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{g.device(port)}"
cd {g.FOLDER}/{job}
sha256sum input.tgz
tail -n 3 job.log
if test -f exitcode; then cat exitcode; else nvidia-smi --query-compute-apps=pid --format=csv,noheader; fi""").strip()
    print(job,status,flush=True)
    assert status.split()[0]==sha(path/"input.tgz")
    return g.poll(port,job)

def finish_job(path,port,variant,parent):
    tag=path.name
    bind(port)
    if not (R/(tag+"_formal")).exists():
        raise RuntimeError("No GPU job to reattach")
    dest=collect(port,tag+"_formal")
    if not (dest.parent/"verified.json").exists():
        result=rounds.verify(dest,parent/"adapter",False)
    else:
        result=read(dest.parent/"verified.json")
    assert result["outputs"]==sha(dest/"responses.jsonl")
    assert result["adapter"]==sha(dest/"adapter/adapter_model.safetensors")
    val=R/(tag+"_val")
    if not (val/"verified.json").exists():
        if (R/(tag+"_val_gpu")).exists():
            raise RuntimeError("Validation exists, must reattach that stage")
        val.mkdir()
        metrics=measure.measure(val,port,variant,dest/"adapter",False)
    else:
        metrics=read(val/"verified.json")
    assert metrics["adapter"]==result["adapter"]
    dump(path/"verified.json",dict(**metrics,train_receipt=result))

def resume_series(p):
    plan=read(p/"plan.json")
    v=plan["arm"]
    port=plan["port"]
    key=p.name
    assert plan["stage"]==key and plan["start"]==2
    # The local package gained a third variant after these two launches.
    # Validate the archived caller and reviewed M-capable version as well as the original trainer.
    additions={"rounds.py":"c452ef3ef265e5c322023f2ad102a0b3c34d40cd0990528dae35c36519b864b3",
               "measure.py":"4923cc8b7eddb5173b064fb86a4e2f871bd6916d2fdc3de36862574eb8c46e60"}
    for name,expected in plan["sha"].items():
        if sha(SRC/name)==expected:
            continue
        archive="rounds_acycle01.py.txt" if v=="A" and name=="rounds.py" else name
        assert sha(R/"source01"/archive)==expected and sha(SRC/name)==additions[name]
    assert dataset(v)==R/"pack02"/v
    stages=[plan["previous"]]
    tracked=[read(R/stages[0]/"verified.json")]
    for epoch in range(2,plan["end"]+1):
        if len(tracked)>=3 and all(tracked[k]["dev"]["loss"]>=tracked[k-1]["dev"]["loss"] for k in [-2,-1]) and all(
            tracked[k]["train"]["loss"]<tracked[k-1]["train"]["loss"] for k in [-2,-1]):
            print("stop after two dev regressions",flush=True)
            break
        name=key+"e"+str(epoch)
        path=R/name
        previous=(V4 if v=="V4" else A) if epoch==2 else R/(stages[-1]+"_formal/result")
        if not (path/"verified.json").exists():
            if path.exists():
                finish_job(path,port,v,previous)
            else:
                assert epoch>2
                path.mkdir()
                rounds.run(path,v,port,R/stages[-1],previous,"both")
        u=read(path/"verified.json")
        assert u["train_receipt"]["parent"]==sha(previous/"adapter/adapter_model.safetensors")
        stages.append(name)
        tracked.append(u)
        dump(p/"status.json",dict(complete=stages,epoch=epoch))
    dump(p/"verified.json",dict(complete=stages,dev=[t["dev"]["loss"] for t in tracked],train=[t["train"]["loss"] for t in tracked]))

def main(out,task):
    assert not ctypes.windll.kernel32.GetConsoleWindow() and task in ("v4cycle02","acycle01","grade03","mix01")
    p=R/task
    before=read(p/"launch.json")
    assert not (p/"verified.json").exists()
    why=dict(reason="Continue original stage under a new local monitor after local or transfer interruption.",original=before,
             time=time.time(),original_log=sha(p/"run.log"),code=sha(Path(__file__)),modules={t.name:sha(t) for t in SRC.glob("*.py")})
    dump(out/"attach.json",why)
    dump(p/(out.name+".json"),dict(resume=out.name,sha=sha(out/"attach.json")))
    robust_download(out)
    if task=="mix01":
        assert not (p/"plan.json").exists() and not (R/"mix01_initial").exists()
        mixed.main(p,[("acycle01",21647),("v4cycle02",21592)])
    elif task=="grade03":
        tags=read(p/"plan.json")["tags"]
        assert not any((p/k).exists() for k in tags)
        score_queue.run(out,tags)
        for name in read(out/"verified.json")["done"]:
            assert (out/name/(name+".verified.json")).exists()
        dump(p/"verified.json",dict(resumed=out.name,**read(out/"verified.json")))
    else:resume_series(p)
    dump(out/"verified_resume.json",dict(target=task,sha=sha(p/"verified.json")))

if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
