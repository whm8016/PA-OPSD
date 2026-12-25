"""Read-only BUPT identity, GPU and SSH/SCP checks on registered endpoints."""
import sys, ctypes, subprocess, concurrent.futures
from pathlib import Path
from ..history_retrieval420 import live_gpu as gpu

def transit(port, source="auto"):
    args=[*gpu.opts,"-o","HostKeyAlias=[gpu.example.invalid]:21592"]
    if source!="auto": args += ["-o","BindAddress="+source]
    def ssh(cmd):return gpu.call("ssh",*args,"-p",str(port),gpu.host,cmd)
    def scp(src,dst):return gpu.call("scp",*args,"-q","-P",str(port),str(src),str(dst))
    return ssh,scp

def probe(port):
    logs=[]
    for address in [sys.argv[2]]:
        ssh,scp=transit(port,address)
        try:
            cmd=f"""set -eu
test "$(id -un)" = "{gpu.host.split('@')[0]}"
hostname
nvidia-smi --query-gpu=uuid,name,memory.free,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid --format=csv,noheader
test -x {gpu.PY}
test -e {gpu.BASE}/config.json
cd {gpu.OLD}
sha256sum scripts/experiments/study_cards/plan_a/train.py"""
            reply=ssh(cmd)
            logs.append(reply)
            print(port,reply,flush=True)
            info=reply.strip().splitlines()
            assert len(info)==3 and info[-1].startswith("12d50cfa5f7e868dec43da67289a14b1fc8a85bc157964ad3a2602ed4234231b")
            uuid,model,free,util=[t.strip() for t in info[1].split(",")]
            assert uuid.startswith("GPU-") and int(free)>20500 and int(util)==0
            assert ssh(f'flock -n "$HOME/opsd-bupt/experiment-{uuid}.lock" true')==""
            check=out/f"{port}.py.txt"
            scp(gpu.host+":opsd-bupt/runs/matched420_bupt_20261215_r1/scripts/experiments/study_cards/plan_a/train.py",check)
            assert gpu.sha(check)==info[-1].split()[0]
            return dict(connected=True,device=uuid,model=model,source=address,logs=logs,scp=True)
        except Exception as err:
            logs.append(repr(err))
            print(port,repr(err),flush=True)
    return dict(connected=False,logs=logs)

if __name__=="__main__":
    out=Path(sys.argv[1])
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    assert subprocess.CREATE_NO_WINDOW and "CREATE_NO_WINDOW" in gpu.call.__code__.co_consts
    ports=list(map(int,sys.argv[3:]))
    gpu.dump(out/"config.json",dict(host=gpu.host,ports=ports,bind=sys.argv[2],flags=subprocess.CREATE_NO_WINDOW))
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        state=dict(zip(ports,pool.map(probe,ports)))
    gpu.dump(out/"status.json",state)
    if not any(s["connected"] for s in state.values()): raise ConnectionError("No verified idle BUPT instance")
