"""Frozen v4 adapter. Stand-alone ablations. No training or prompt changes in the runner."""
from .common import B,HERE,PORTS,NEW,dump,save,sha,rows,read,records
from ..history_retrieval420 import live_gpu as gpu
from ..skill_evolution.transfer import host
import sys,ctypes,concurrent.futures,subprocess
from pathlib import Path
R=B/'harness_v5_20261223_r1'
V=B/'teaching_v4_sft420_20261223_r1'
A=V/'train01_formal/result/adapter'
REMOTE='opsd-bupt/runs/'+V.name+'/train01_formal/result/adapter'
PIN=read(V/'release01/verified.json')['adapter']
CFG=sha(A/'adapter_config.json')
assert PIN==sha(A/'adapter_model.safetensors') and PIN.startswith('8618589c')
def access(out,port):
    ssh,scp=gpu.transit(port)
    try:
        cmd=f"""set -eu
hostname; whoami
nvidia-smi --query-gpu=uuid,name,memory.free,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
ps -u "$(whoami)" -o pid,etime,comm | grep -E "python|train|queue|watch|bash" || true
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader)
flock -n "$HOME/opsd-bupt/experiment-$uuid.lock" true || echo locked
test -x {gpu.PY}; test -f {gpu.BASE}/config.json
sha256sum {REMOTE}/adapter_model.safetensors {REMOTE}/adapter_config.json
date -Is"""
        msg=ssh(cmd)
        (out/f'{port}.txt').write_text(msg,encoding='utf8')
        who=msg.splitlines()
        uuid,_,free,util=who[2].split(', ')
        assert who[1]==host.split('@')[0] and uuid.startswith('GPU-') and PIN in msg and CFG in msg
        dst=out/f'adapter{port}.json'
        scp(host+':'+REMOTE+'/adapter_config.json',dst)
        assert sha(dst)==CFG
        return dict(connected=True,uuid=uuid,free=int(free),util=int(util),lock='locked' in msg,adapter=PIN,config=CFG)
    except Exception as e:
        return dict(connected=False,error=str(e)[:1200])
def run(out,mode,*args):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    if mode=='access':
        dump(out/'config.json',dict(port=PORTS,source=sha(Path(__file__)),adapter=PIN,flags=subprocess.CREATE_NO_WINDOW))
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            result=dict(zip(PORTS,pool.map(lambda port:access(out,port),PORTS)))
        dump(out/'status.json',result);print(result);return
    from .v5_stage import stage,launch
    if mode=='pack':stage(out,*args)
    else:launch(out,mode,*args)
if __name__=='__main__':run(Path(sys.argv[1]),*sys.argv[2:])
