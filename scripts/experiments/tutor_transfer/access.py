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
if kill -0 14469 2>/dev/null;then
  echo prior_running
  tail -c 320 runs/math_weight_20261216_r1/fit01/run.log
  echo
fi
sha256sum runs/grounded_opd_bupt_20261215_r1/uniform/adapter/adapter_model.safetensors
sha256sum runs/tutor_lineage_20261216_r1/fit01/result/live3/adapter_model.safetensors
""")
    assert 'GPU-af010b30-c2c9-0001-64e2-2d6e49137f8b' in info
    assert 'fe59a5ec2d40608ff06d9c10a81a6104cacdacaadb8816e227f29c0d12a731a2' in info
    assert 'd4af9ecd9dc0febf5244995511b476e507efcb4f88eeefb5ed496cca722ac2f0' in info
    write(o/'checked.json',dict(port=21592,hidden=True,info=info));print(info)
if __name__=='__main__':
    if sys.argv[1]=='hidden':
        r=sp.run([sys.executable,'-B','-X','utf8','-m',__spec__.name,sys.argv[2]],capture_output=True,creationflags=sp.CREATE_NO_WINDOW)
        print((r.stdout+r.stderr).decode('utf8','replace')[-1000:]);sys.exit(r.returncode)
    run(Path(sys.argv[1]))
