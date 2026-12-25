"""Hash all local returns from this run, check the same UUID twice, and, only if idle, use the project popup."""
import re,sys,time
from . import R,PORT,UUID,read,sha,dump,hidden,transport
from ..tutor_loss20 import idle as original

def artifacts():
    checked={}
    for p in R.glob("*/launched.json"):
        folder=p.parent
        launch=read(p)
        if UUID not in launch["command"]: continue
        dev=read(folder/"device.json")
        assert dev["port"]==PORT and dev["uuid"]==UUID
        receipt=read(folder/"returned.json")
        assert receipt["source"]==launch["remote"]=="opsd-bupt/runs/"+R.name+"/"+folder.name
        assert sha(folder/"send.tgz")==launch["sha"] and sha(folder/"return.tar")==receipt["archive"]
        assert all(sha(folder/name)==h for name,h in receipt["files"].items())
        assert all(sha(folder/"payload"/name)==h for name,h in read(folder/"payload/bind.json")["sha"].items())
        if receipt["exit"]!=0:
            evidence=folder/"closed_failure.json"
            other=R/read(evidence)["replacement"]
            assert other.parent==R and read(other/"returned.json")["exit"]==0
            assert sha(other/"verified.json")==read(evidence)["verified"]
        else:evidence=folder/"verified.json"
        checked[folder.name]=dict(verified=sha(evidence),exit=receipt["exit"],returned=sha(folder/"returned.json"))
    assert checked
    return checked

def run(mode,tag):
    assert mode in ("check","remind","files") and re.fullmatch("idle[0-9]+",tag)
    folder=R/tag
    folder.mkdir()
    hidden()
    remote,_=transport()
    original.bind=remote.bind
    files=artifacts()
    dump(folder/"artifacts.json",dict(device=UUID,port=PORT,files=files,released=False,at=original.now()))
    if mode=="files":return
    a=original.snapshot()
    dump(folder/"first.json",a)
    time.sleep(8)
    b=original.snapshot()
    dump(folder/"second.json",b)
    idle=bool(a["idle"] and b["idle"])
    dump(folder/"verified.json",dict(device=UUID,port=PORT,n=len(files),released=False,idle=idle,at=original.now()))
    print("checked",a,b,flush=True)
    if idle and mode=="remind":
        original.notify(folder)
if __name__=="__main__":run(*sys.argv[1:])
