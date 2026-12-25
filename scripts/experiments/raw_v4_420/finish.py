"""Verify returned archives and the absence of compute or queued work before reminding the owner."""
import sys,time
from ..sft_foundation23.common import *
from .first import setup
from .series import retry_transport
from ..tutor_loss20 import idle

def main(out,port,access,queue):
    root=out.parent
    setup(root,port,access)
    uuid=gpu.device(port)
    while not (root/queue/"exit.txt").exists():time.sleep(15)
    assert (root/queue/"exit.txt").read_text().strip()=="0"
    report=read(root/queue/"verified.json")
    assert len(report["complete"])==4
    resumed="generation" in report
    if resumed:
        old=read(root/"e4_formal/config.json")
        final=read(root/"e4_formal/verified.json")
        saved=root/final["snapshot"]
        assert final["recovery"]==queue and final["adapter"]==report["val"]["adapter"]
        assert final["outputs"]==report["generation"]["outputs"]==sha(root/"e4_formal/result/responses.jsonl")
        assert final["adapter"]==sha(root/"e4_formal/result/adapter/adapter_model.safetensors")
        assert sha(saved/"saved.tgz")==read(saved/"verified.json")["archive"]
        assert sha(root/"e4_formal/input.tgz")==read(saved/"config.json")["input"]
        assert final["updates"]==105 and final["dev"]==140 and report["generation"]["updates"]==0
    archives={}
    for cfg in root.glob("*/config.json"):
        x=read(cfg)
        if "cmd" not in x or "uuid" not in x:continue
        d=cfg.parent
        assert x["hidden"] and x["flags"]==0x08000000
        if resumed and d.name=="e4_formal":
            assert x["uuid"]==read(saved/"config.json")["original"]
            continue
        if resumed and not d.name.startswith((queue+"_", "e4_val_gpu")):
            assert x["uuid"]==old["uuid"] and x["port"]==old["port"]
        else:
            assert x["uuid"]==uuid and x["port"]==port
        assert (d/"progress.log").read_text(encoding="utf8").strip().endswith("DONE 0")
        archives[d.name]=sha(d/"return.tgz")
        assert read(d/"transfer.json")==dict(sha=archives[d.name],port=port)
    assert len(archives)==(14 if resumed else 13)
    dump(out/"artifacts.json",archives)
    ssh,_=retry_transport(gpu.transit)(port)
    cmd=f"""set -eu
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{uuid}"
nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid --format=csv,noheader
ps -u "$(id -un)" -o comm= | grep -E '^(python[0-9.]*|flock|accelerate|torchrun|sbatch|srun|sleep|nohup|tmux|queue|screen)$' || true
flock -n "$HOME/opsd-bupt/experiment-{uuid}.lock" true || echo locked
if command -v squeue >/dev/null; then squeue -h -u "$(id -un)" -o '%i %T' || echo check-scheduler; fi
if command -v atq >/dev/null; then atq || echo check-atq; fi"""
    logs=[]
    for i in range(2):
        if i:time.sleep(10)
        logs.append(ssh(cmd).strip())
    ok=all(len(s.splitlines())==1 and s.split(",")[0]==uuid and int(s.split(",")[1])<800 and int(s.split(",")[2])==0 for s in logs)
    dump(out/"status.json",dict(port=port,logs=logs,idle=ok,released=False))
    if ok:
        idle.PORT=port
        idle.notify(out)
if __name__=="__main__":main(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
