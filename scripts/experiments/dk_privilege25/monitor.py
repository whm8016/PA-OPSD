"""Grade each verified group once. Notify only after two idle observations."""
import subprocess
import sys
import time
from unittest.mock import patch
from ..main24 import finish
from ..tutor_loss20 import idle
from ..opd_evolution_research.adaptive.bridge import Bridge
from ..skill_evolution.transfer import host
from . import R,GPU,PORT,now,read,sha,dump,hidden

def grade_after(arm):
    job=R/(arm+"_fit01")
    while not (job/"verified.json").is_file():
        if (job/"returned.json").is_file() and read(job/"returned.json")["exit"]!=0:
            raise RuntimeError("GPU worker failed, see "+str(job))
        time.sleep(12)
    if not (R/(arm+"_score01")/"verified.json").exists():
        subprocess.run([sys.executable,"-B","-X","utf8","-u","-m",__package__+".grade",arm,job.name,arm+"_score01"],
                       check=True,creationflags=subprocess.CREATE_NO_WINDOW)

def notice(tag):
    folder=R/tag
    folder.mkdir()
    completed={}
    for arm in ["demo","live"]:
        for phase in ["smoke","fit"]:
            job=R/(arm+"_"+phase+"01")
            ret=read(job/"returned.json")
            assert ret["exit"]==0 and sha(job/"return.tar")==ret["archive"]
            assert all(sha(job/k)==v for k,v in ret["files"].items())
            completed[job.name]=sha(job/"verified.json")
    assert {p.parent.name for p in R.glob("*/launched.json")}==set(completed)
    ctl=Bridge(R,host,PORT,GPU)
    with patch.object(finish,"UUID",GPU):
        checks=[finish.snapshot(ctl)]
        time.sleep(7)
        checks.append(finish.snapshot(ctl))
    info=dict(at=now(),verified=completed,checks=checks,port=PORT,uuid=GPU,released=False)
    dump(folder/"verified.json",info)
    print(info,flush=True)
    if all(c["idle"] for c in checks):
        idle.PORT=PORT
        idle.notify(folder)

if __name__=="__main__":
    hidden()
    if sys.argv[1]=="grade":
        for arm in ["demo","live"]:
            grade_after(arm)
    else:
        while not (R/"live_fit01/verified.json").exists():
            time.sleep(14)
        notice(sys.argv[1])
