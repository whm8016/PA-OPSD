"""Hidden dual-lane scheduler for the validated V4 adapter."""
from ..sft_foundation23.common import *
from ..raw_v4_420.series import retry_transport
import sys,ctypes,time,shutil,subprocess
HERE=Path(__file__).parent
PARENT=remote(V4/"adapter")
def init(out,port):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    root=out.parent
    access=read(root/"access01/status.json")[str(port)]
    pin=read(root/f"pin01/{port}.json")
    uuid=access["device"]
    assert access["connected"] and access["scp"] and uuid==pin["device"] and pin["parent"]==V4_SHA
    assert pin["base"]["base_revision"]==BASE and sha(V4/"adapter/adapter_model.safetensors")==V4_SHA
    gpu.ROOT=root
    gpu.FOLDER="opsd-bupt/runs/"+root.name
    gpu.device=lambda p:uuid if p==port else None
    gpu.transit=retry_transport(gpu.transit)
    dump(out/"config.json",dict(port=port,device=uuid,base=BASE,parent=V4_SHA,entry=sha(Path(__file__)),args=sys.argv[2:],hidden=True,flags=subprocess.CREATE_NO_WINDOW))
    return root,uuid

def probe(out,port,arm,material):
    root,uuid=init(out,port)
    assert arm in ('B','E')
    f=R/'transfer01/M/train.jsonl' if material=='public' else root/material/'fit.jsonl'
    ref=rows(R/'transfer01/M/train.jsonl')
    assert len(ref)==128 and [x['id'] for x in ref]==read(B/'pedagogical_planning/structure128_20261220_r1/data01/panel.json')['fit']
    assert all(x['public']==y['public'] and x['id']==y['id'] for x,y in zip(rows(f),ref,strict=True))
    t=B/'teachcheck_20261221_r1/c_full01/payload'
    assert sha(t/'code.zip')==read(t/'bind.json')['sha']['code.zip']
    files={'fit.jsonl':f,'probe.py':HERE/'probe.py','base_verification.json':SRC/'base_verification.json','code.zip':t/'code.zip'}
    cmd=f"""{gpu.PY} -B -m zipfile -e code.zip .
{ENV}{gpu.PY} -B -u probe.py --base {gpu.BASE} --adapter {PARENT} --pin . --fit fit.jsonl --out result --arm {arm}"""
    name=out.name+'_gpu'
    answer=gpu.launch(port,name,files,cmd)
    dump(out/'received.json',dict(fit=sha(f),arm=arm,files={p.name:sha(p) for p in answer.glob('*') if p.is_file()}))
if __name__=='__main__':
    probe(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
