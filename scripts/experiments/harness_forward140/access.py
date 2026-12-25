from pathlib import Path
import sys,ctypes,subprocess,concurrent.futures
from ..history_retrieval420.live_gpu import transit,device,OLD,BASE,PY,read,dump,sha,ROOT
out=Path(sys.argv[1])
assert not ctypes.windll.kernel32.GetConsoleWindow()
pin=read(ROOT/'train02_retain_formal/verified.json')['sha']
ports=[21592,21647]
def one(port):
    ssh,scp=transit(port)
    uuid=device(port)
    target='$HOME/opsd-bupt/runs/'+ROOT.name+'/train02_retain_formal/result/adapter'
    cmd=f"""set -eu
date -Is
hostname
whoami
nvidia-smi --query-gpu=uuid,name,memory.free,utilization.gpu --format=csv,noheader
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{uuid}"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
ps -u "$(whoami)" -o pid,etime,comm | grep -E "python|train|queue|watch|bash" || true
flock -n "$HOME/opsd-bupt/experiment-{uuid}.lock" true || echo locked
test -x {PY}
test -f {BASE}/config.json
sha256sum {target}/adapter_model.safetensors {target}/adapter_config.json {OLD}/scripts/experiments/study_cards/plan_a/train.py {OLD}/scripts/experiments/study_cards/content_compare.py {OLD}/scripts/experiments/study_cards/content_opsd.py
"""
    try:
        result=ssh(cmd)
        (out/f'{port}.txt').write_text(result,encoding='utf8')
        print(port,result[:550])
        assert pin in result
        src='opsd-bupt/runs/'+ROOT.name+'/train02_retain_formal/result/adapter/adapter_config.json'
        dst=out/f'config{port}.json'
        from ..skill_evolution.transfer import host
        scp(host+':'+src,dst)
        assert sha(dst)==sha(ROOT/'train02_retain_formal/result/adapter/adapter_config.json')
        return dict(connected=True,device=uuid,pin=pin,reply=sha(out/f'{port}.txt'))
    except Exception as e:
        print(port,str(e)[:500])
        return dict(connected=False,error=str(e)[:500])
dump(out/'config.json',dict(ports=ports,source=sha(Path(__file__)),flags=subprocess.CREATE_NO_WINDOW,adapter=pin))
with concurrent.futures.ThreadPoolExecutor(2) as pool:info=dict(zip(ports,pool.map(one,ports)))
dump(out/'status.json',info)
