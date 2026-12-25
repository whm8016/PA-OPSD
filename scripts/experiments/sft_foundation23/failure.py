"""Preserve exact interrupted step without touching running processes or publishing a model."""
import sys
from .common import *
from ..skill_evolution.transfer import host
out=Path(sys.argv[1])
job=R/sys.argv[2]
config=read(job/"config.json")
port=config["port"]
ssh,scp=gpu.transit(port)
where="opsd-bupt/runs/"+R.name+"/"+job.name
assert config["uuid"]==gpu.device(port)
status=ssh(f"set -eu; cd {where}; cat exitcode; sha256sum train.py evaluate.py config.json result/steps.jsonl result/rollouts.jsonl")
lines=status.splitlines()
assert lines[0]=="1"
for row in lines[1:]:
    pin,f=row.split()
    if not f.startswith("result/"):
        assert pin==config["files"][f]
    else:
        dest=out/Path(f).name
        scp(host+":"+where+"/"+f,dest)
        assert sha(dest)==pin
(out/"checksums.txt").write_text(status,encoding="utf8")
short=R/sys.argv[3]/"result"
s=rows(short/"steps.jsonl")[0];full=rows(out/"steps.jsonl")[0]
pairs=list(zip(rows(short/"rollouts.jsonl"),rows(out/"rollouts.jsonl"),strict=True))
assert len(pairs)==4 and all(x["prompt"]==y["prompt"] and x["tokens"]==y["tokens"] for x,y in pairs)
dump(out/"verified.json",dict(short=s,formal=full,matched_loss=s["loss"]==full["loss"],matched_inputs=4,
     max_grad_gap=max(abs(a-b) for x,y in pairs for a,b in zip(x["grad"],y["grad"],strict=True))))
