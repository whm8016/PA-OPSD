"""Read-only verification when an instance has returned to service. Never use the GPU before checking the pinned user's files."""
import sys,ctypes,time
from .common import *
def main(out,port):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    old=bind(port)
    tag="v4cycle02e4"
    conf=read(R/(tag+"_formal/config.json"))
    assert conf['port']==port and conf['uuid']==old
    ssh,_=gpu.transit(port)
    cmd=f"""set -eu
test "$(id -un)" = "{gpu.host.split('@')[0]}"
hostname
date -Is
nvidia-smi --query-gpu=uuid,name,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid --format=csv,noheader
cd {gpu.FOLDER}
sha256sum {tag}_formal/input.tgz {tag}_formal/return.tgz
sha256sum {tag}_formal/result/adapter/adapter_model.safetensors
if test -d {tag}_val_gpu; then ls -1 {tag}_val_gpu; else echo absent; fi"""
    val=ssh(cmd)
    (out/"remote.txt").write_text(val,"utf8")
    print(val,flush=True)
    for file in ("input.tgz","return.tgz","result/adapter/adapter_model.safetensors"):
        assert sha(R/(tag+"_formal")/file) in val
    assert val.count('GPU-')==1
    current=val.splitlines()[2].split(",")[0]
    assert current.startswith("GPU-") and "4090" in val
    dump(out/"verified.json",dict(port=port,prev=old,current=current,origin=sha(R/(tag+"_formal")/'verified.json'),
        status=sha(out/'remote.txt'),observed=time.time()))
if __name__=="__main__":main(Path(sys.argv[1]),int(sys.argv[2]))
