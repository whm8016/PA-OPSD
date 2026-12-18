from pathlib import Path
from ..skill_evolution.transfer import host,ssh,scp,sha
from ..tutor_repair.task import read,write
import sys,ctypes,subprocess as sp
def run(o):
    o.mkdir()
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
    assert host.endswith('@10.160.17.102')
    from ..skill_evolution import transfer
    assert '"21592"' in Path(transfer.__file__).read_text('utf8')
    info=ssh("""set -eu
cd ~/opsd-bupt
hostname;date -Is
nvidia-smi --query-gpu=uuid,memory.total,memory.free,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv
sha256sum runs/tutor_transfer_20261216_r1/phase03/result/live/{adapter_config.json,adapter_model.safetensors}
sha256sum runs/tutor_transfer_20261216_r1/phase03/result/live_train.jsonl
""")
    m=read(o.parent/'probe01_in/manifest.json')
    for key in ['parent','previous','config']:assert m[key] in info
    uuid,=[s.split(',')[0] for s in info.splitlines() if s.startswith("GPU-")]
    write(o/'checked.json',dict(port=21592,uuid=uuid,hidden=True,info=info));print(info)
if __name__=='__main__':
    if sys.argv[1]=='hidden':
        r=sp.run([sys.executable,'-B','-X','utf8','-m',__spec__.name,sys.argv[2]],capture_output=True,creationflags=sp.CREATE_NO_WINDOW)
        print((r.stdout+r.stderr).decode('utf8','replace')[-1000:]);sys.exit(r.returncode)
    run(Path(sys.argv[1]))
