"""Rebuild short and official inputs offline. Exit before SSH and compare every file and command with the actual upload."""
import sys, shutil
from unittest.mock import patch
from .common import *
from . import rounds
from .training_receipt import validate_input

class Rebuilt(Exception): pass
def run(out):
    jobs=[]
    (out/"source02").mkdir()
    shutil.copyfile(R/"source02/train.py",out/"source02/train.py")
    def check(port,name,files,cmd):
        old=R/name
        frozen=read(old/"config.json")
        assert (port,cmd)==(frozen["port"],frozen["cmd"])
        targets=validate_input(old)
        now={k:sha(f) for k,f in files.items()}
        assert now==targets,(name,[(k,t,now[k]) for k,t in targets.items() if now[k]!=t])
        jobs.append(dict(name=name,n_files=len(files),hashes=now,cmd=cmd))
        print("identical",name,len(files),flush=True)
        raise Rebuilt()
    with patch.object(rounds,"R",out),patch.object(rounds.gpu,"launch",check):
        for variant,initial,root,steps in [
            ("V4","v4val01",V4,read(R/"v4cycle02/verified.json")["complete"][1:]),
            ("A","aval01",A,read(R/"acycle01/verified.json")["complete"][1:]),
            ("M","mix01_initial",V4,["mix01"])]:
            for tag in steps:
                val=read(R/initial/"verified.json")
                parent=root/"adapter"
                short=read(R/(tag+"_smoke/verified.json"))
                port=read(R/(tag+"_formal/config.json"))["port"]
                for mini in (True,False):
                    try:rounds.train(out/tag,port,variant,parent,val,mini,None if mini else short)
                    except Rebuilt:pass
                root=R/(tag+"_formal/result")
                initial=tag
    assert len(jobs)==12
    save(out/"packages.jsonl",jobs)
    dump(out/"verified.json",dict(jobs=len(jobs),files=sum(x["n_files"] for x in jobs),commands=12,
         trainer=sha(SRC/"train.py"),launcher=sha(SRC/"rounds.py"),check=sha(Path(__file__)),archive=sha(out/"packages.jsonl"),
         api=0,remote=0,updates=0))
if __name__=="__main__":run(Path(sys.argv[1]))
