"""Read-only check of the saved epoch 4, never start or change an experiment."""
from .access import transit
from ..history_retrieval420.live_gpu import sha,dump,read
import ctypes,time,sys,concurrent.futures
from pathlib import Path

def fetch(port):
    ssh,_=transit(port)
    expected=sha(out.parent/"e4_formal/input.tgz")
    cmd=f"""set -eu
test "$(id -un)" = "EXAMPLE_USER"
cd "$HOME/opsd-bupt/runs/{out.parent.name}/e4_formal"
echo '{expected}  input.tgz' | sha256sum -c -
date -Is
hostname
nvidia-smi --query-gpu=uuid,name,memory.free,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid --format=csv,noheader
sha256sum result/adapter/adapter_model.safetensors
wc -l result/steps.jsonl result/responses.jsonl
tail -n 3 job.log
if test -f exitcode; then echo EXIT $(cat exitcode); else echo pending; fi
if test -f checksum; then cat checksum; fi"""
    try:
        msg=ssh(cmd)
        assert "8cb3ddcdbd5df5fe663bad4e8e686acbcd2b118b9f6ea101cdb03270f4670bf0" in msg
        return dict(ok=True,port=port,report=msg)
    except Exception as e:
        return dict(ok=False,port=port,reason=str(e))

if __name__=="__main__":
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    out=Path(sys.argv[1])
    ports=list(map(int,sys.argv[3:]))
    assert out.parent.name=="raw_v4_420_20261223_r1"
    dump(out/"config.json",dict(ports=ports,entry=sha(Path(__file__)),input=sha(out.parent/"e4_formal/input.tgz")))
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for j in range(int(sys.argv[2])):
            if j:time.sleep(90)
            response=list(pool.map(fetch,ports))
            print(time.time(),response,flush=True)
            dump(out/f"attempt{j:02}.json",response)
            if any(x["ok"] for x in response):break
    dump(out/"status.json",response)
