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
for f in runs/tutor_transfer_20261216_r1/phase0{1,2,3}/result/live/adapter_model.safetensors;do sha256sum "$f";done
sha256sum runs/grounded_opd_bupt_20261215_r1/uniform/adapter/adapter_model.safetensors
sha256sum runs/tutor_lineage_20261216_r1/fit01/result/live3/adapter_model.safetensors
""")
    for h in read(o.parent/'probe01_in/manifest.json')['snapshots'].values():assert h in info
    assert 'fe59a5ec2d40608ff06d9c10a81a6104cacdacaadb8816e227f29c0d12a731a2' in info
    assert 'd4af9ecd9dc0febf5244995511b476e507efcb4f88eeefb5ed496cca722ac2f0' in info
    write(o/'checked.json',dict(port=21592,hidden=True,info=info));print(info)
if __name__=='__main__':
    if sys.argv[1]=='hidden':
        r=sp.run([sys.executable,'-B','-X','utf8','-m',__spec__.name,sys.argv[2]],capture_output=True,creationflags=sp.CREATE_NO_WINDOW)
        print((r.stdout+r.stderr).decode('utf8','replace')[-1000:]);sys.exit(r.returncode)
    run(Path(sys.argv[1]))
