"""Read-only availability check for the two previously confirmed BUPT endpoints."""
import os
import re
import subprocess
import sys

from ..skill_evolution.transfer import call, host, opts
from . import IDENTITY, PORT, R, UUID, dump, hidden, now, read, sha


def inspect_port(dest,port):
    hidden()
    options=list(opts)
    if port==PORT:
        ref=IDENTITY
        expected=UUID
        assert read(R/"access01/verified.json")["uuid"]==expected
    else:
        assert port==21647
        prior=R.parent/"correction22_20261220_r1"
        ref=prior/"access01/access.json"
        known=read(prior/"connect05/21647.json")
        assert sha(ref)==known["ref"] and read(ref)["host"]==host
        expected=known["uuid"]
        options+=["-o","HostKeyAlias=[gpu.example.invalid]:21592"]
    assert read(ref)["uuid"]==expected and read(ref)["port"]==port
    before=now()
    try:
        info=call("ssh",*options,"-p",str(port),host,
                  "date -Is; nvidia-smi --query-gpu=uuid,name,memory.free,utilization.gpu --format=csv,noheader")
        valid=expected in info
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        info=str(e)[-330:]
        valid=False
    dump(dest/(str(port)+".json"),dict(expected=expected,at=before,port=port,ref=sha(ref),info=info,
                                     verified=valid,at_end=now(),api=0))
    print(port,valid,info,flush=True)


if __name__=="__main__":
    tag=sys.argv[1]
    assert re.fullmatch("links[0-9]{2}",tag)
    d=R/tag
    if len(sys.argv)==2:
        d.mkdir()
        with (d/"log.txt").open("xb") as f:
            p=subprocess.Popen([sys.executable,"-B","-X","utf8","-m",__spec__.name,tag,"child"],
                               creationflags=subprocess.CREATE_NO_WINDOW,
                               env={**os.environ,"PYTHONHASHSEED":"0"},stdin=subprocess.DEVNULL,
                               stdout=f,stderr=subprocess.STDOUT)
        dump(d/"process.json",dict(pid=p.pid,source=sha(__file__),start=now()))
        print(p.pid)
    else:
        assert sys.argv[2]=="child"
        for port in [21647,PORT]:
            inspect_port(d,port)
