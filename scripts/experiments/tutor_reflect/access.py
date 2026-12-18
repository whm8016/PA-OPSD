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
for f in runs/tutor_lineage_20261216_r1/fit01/result/live3/adapter_model.safetensors runs/tutor_order_20261217_r1/fit05/result/live{1,2,3}/adapter_model.safetensors;do sha256sum "$f";done
""")
    assert read(o.parent/'binding.json')['parent'] in info
    assert all(u in info for u in read(o.parent/"binding.json")["versions"].values())
    uid=next(x.split(',')[0] for x in info.splitlines() if x.startswith('GPU-'))
    assert uid==read(o.parent/'binding.json')['uuid']
    assert 'StrictHostKeyChecking=yes' in transfer.opts
    write(o/'checked.json',dict(port=21592,uuid=uid,hidden=True,info=info));print(info)
if __name__=='__main__':
    if sys.argv[1]=='hidden':
        r=sp.run([sys.executable,'-B','-X','utf8','-m',__spec__.name,sys.argv[2]],capture_output=True,creationflags=sp.CREATE_NO_WINDOW)
        print((r.stdout+r.stderr).decode('utf8','replace')[-1000:]);sys.exit(r.returncode)
    run(Path(sys.argv[1]))
