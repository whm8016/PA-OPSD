"""Read-only verification of one active GPU job on the reconnected server."""
from .first import setup
from ..sft_foundation23.common import *
import sys
out=Path(sys.argv[1])
port=int(sys.argv[2])
setup(out.parent,port,sys.argv[3])
job=sys.argv[4]
assert job in {"recovery01_probe","recovery01_tail","e4_val_gpu"}
ssh,_=gpu.transit(port)
msg=ssh(f"""set -eu
cd {gpu.FOLDER}/{job}
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{gpu.device(port)}"
date -Is
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader,nounits
ps -u "$(id -un)" -o pid,etime,pcpu,state,comm | grep -E '(python|bash|flock)' || true
tail -n 8 job.log
if test -e result/responses.jsonl; then wc -l result/responses.jsonl; fi
if test -e exitcode; then cat exitcode; fi""")
print(msg,flush=True)
dump(out/"verified.json",dict(port=port,job=job,output=msg))
