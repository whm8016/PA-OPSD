"""Pinned identity and base check, no model update."""
import concurrent.futures,sys,ctypes
from ..sft_foundation23.common import *
from ..raw_v4_420.access import transit
def run(port):
    pin=read(out.parent/"access01/status.json")[str(port)]["device"]
    ssh,_=transit(port)
    v=read(SRC/"base_verification.json")
    assert v["base_revision"]==BASE
    h="\n".join(f"{val}  {k}" for k,val in v["verified"].items())
    a=remote(V4/"adapter")
    msg=ssh(f"""set -eu
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{pin}"
df -h "$HOME"
cd {a}
echo '{V4_SHA}  adapter_model.safetensors' | sha256sum -c -
echo '{sha(V4/"adapter/adapter_config.json")}  adapter_config.json' | sha256sum -c -
{gpu.PY} -B -c 'import torch; print(torch.__version__,torch.version.cuda,torch.cuda.is_bf16_supported());assert torch.cuda.is_bf16_supported()'
cd {gpu.BASE}
sha256sum -c - <<'CHECK'
{h}
CHECK
""")
    print(port,msg,flush=True)
    dump(out/f"{port}.json",dict(port=port,device=pin,base=v,parent=V4_SHA,report=msg))
if __name__=="__main__":
    out=Path(sys.argv[1])
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(run,[21592,21647]))
