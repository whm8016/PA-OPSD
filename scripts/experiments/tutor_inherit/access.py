"""Hidden, strict-key transport for this specific BUPT instance."""
from pathlib import Path
import ctypes,sys,subprocess as sp
from ..skill_evolution.transfer import host,ssh,scp,sha
from ..tutor_repair.task import write
def main(out):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    assert host.endswith('@10.160.17.102')
    out.mkdir()
    info=ssh('set -e; cd ~/opsd-bupt; hostname; date -Is; nvidia-smi --query-gpu=name,memory.total,memory.free,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv; df -h .; test -e venv-official-opsd-cu128-20261209/bin/python; cd runs/grounded_opd_bupt_20261215_r1; sha256sum uniform/adapter/adapter_model.safetensors; test -d pin')
    print(info,flush=True)
    assert 'd4af9ecd9dc0febf5244995511b476e507efcb4f88eeefb5ed496cca722ac2f0' in info
    f=out/'adapter_config.json'
    scp(host+':opsd-bupt/runs/grounded_opd_bupt_20261215_r1/uniform/adapter/adapter_config.json',str(f))
    assert sha(f)=='16bbc533a256daa7ad47adf1afbb47a448d98f6ad16521edfb9a9a546d1fdb28'
    write(out/'checked.json',dict(info=info,hidden=True,port=21592,config=sha(f)))
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='hidden':
        sys.exit(sp.run([sys.executable,'-X','utf8','-u','-m',__spec__.name,sys.argv[2]],creationflags=sp.CREATE_NO_WINDOW).returncode)
    main(Path(sys.argv[1]))
