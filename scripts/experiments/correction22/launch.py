"""Default to idle-only launch. Forward probes can explicitly join the existing per-device wait queue."""
import os,time,re
from . import PORT,UUID,R,ACCESS,read,dump,sha,transport
def run(job, limit=9000):
    line=os.environ.get("OPSD_C22_LINE")
    if line:
        from .shared import submit
    remote,batch=transport()
    assert job.parent==R and re.fullmatch("[a-z0-9_]+",job.name)
    s=remote.bind(R)
    cfg=read(job/"payload/bind.json")
    assert cfg["plan"]==sha(R/"plan.json") and cfg["uuid"]==UUID
    assert all(sha(job/"payload"/f)==h for f,h in cfg["sha"].items())
    if not (job/"launched.json").exists():
        if line:
            submit(job,limit,remote,s,line)
        else:
            deadline=time.monotonic()+limit
            while True:
                busy=remote.queue()
                if not busy:break
                print("queued",PORT,job.name,busy,flush=True)
                assert time.monotonic()<deadline
                time.sleep(18)
            print("ready",PORT,job.name,flush=True)
    queued=(job/"device.json").exists() and read(job/"device.json").get("wait_card",False)
    batch.run_job(R,job.name,limit+(14520 if queued else 0))
    ret=read(job/"returned.json")
    sent=read(job/"launched.json")
    assert ret["source"]==sent["remote"]==s.WHERE+"/"+job.name and sha(job/"send.tgz")==sent["sha"]
    assert ret["exit"]==0 and ret["archive"]==sha(job/"return.tar")
    assert all(sha(job/k)==h for k,h in ret["files"].items())
    assert read(job/"device.json")["uuid"]==cfg["uuid"]==UUID
    assert read(R/ACCESS/"verified.json")["roundtrip"]
    return cfg
