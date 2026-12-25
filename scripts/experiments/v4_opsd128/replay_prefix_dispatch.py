"""Headless, single-lane launcher. Requires the approved E run and the local replay manifest."""
import sys
import zipfile
from pathlib import Path
from . import replay_prefix as rp
from .dispatch import init,HERE,PARENT,SRC,gpu,ENV


def files_for(root,prep):
    job=root/"E_full01_gpu"
    pack=job/"payload"
    cfg=rp.read(job/"config.json")
    signed=rp.read(prep/"verified.json")
    assert signed["source"]==rp.sha(HERE/"replay_prefix.py")
    assert signed["panel"]==rp.sha(prep/"panel.jsonl")
    assert signed["blind"]==rp.sha(prep/"events.csv")
    assert cfg["files"]["bind.json"]==rp.sha(pack/"bind.json")==rp.BIND
    assert rp.read(pack/"bind.json")["sha"]=={k:v for k,v in cfg["files"].items() if k!="bind.json"}
    assert rp.sha(job/"verified.json")==rp.VERIFIED
    assert rp.sha(job/"result/rollouts.jsonl")==rp.ROLLOUT
    assert rp.sha(root/"materials03/fit.jsonl")==rp.PANEL
    assert rp.bind(rp.read(SRC/"base_verification.json"))==rp.PIN
    assert all(rp.sha(pack/k)==v for k,v in cfg["files"].items())
    assert rp.rows(prep/"panel.jsonl")==rp.panel(root)[0]
    files={k:pack/k for k in cfg["files"]}
    files.update({"panel.jsonl":prep/"panel.jsonl","prep.json":prep/"verified.json",
         "rollouts.jsonl":job/"result/rollouts.jsonl","verified.json":job/"verified.json",
         "materials.jsonl":root/"materials03/fit.jsonl","base_verification.json":SRC/"base_verification.json",
         "replay_prefix.py":HERE/"replay_prefix.py","replay_prefix_gpu.py":HERE/"replay_prefix_gpu.py"})
    with zipfile.ZipFile(files["code.zip"]) as z:
        assert all(not x.startswith("/") and ".." not in x and x.endswith(".py") for x in z.namelist())
    for k,path in files.items():
        if k.endswith(".py"):
            compile(path.read_bytes(),k,"exec")
    return files


def launch(out,port,prep="replayPrep01"):
    root,uuid=init(out,port)
    assert rp.read(root/"access02/status.json")[str(port)]["device"]==uuid
    files=files_for(root,root/prep)
    hashes={n:rp.sha(f) for n,f in files.items()}
    rp.write(out/"plan.json",dict(port=port,uuid=uuid,parent=rp.PARENT,files=hashes,prep=prep,students=128,
        arms=rp.ARMS,batch=1,cache=False,updates=0,api=0,entry=rp.sha(Path(__file__))))
    cmd=f"""{gpu.PY} -B -m zipfile -e code.zip .
{ENV}{gpu.PY} -B -u replay_prefix_gpu.py --base {gpu.BASE} --adapter {PARENT} --pin . --out result"""
    folder=gpu.launch(port,out.name+"_gpu",files,cmd)
    received=rp.read(folder/"done.json")
    assert received["updates"]==received["api"]==0 and received["forwards"]==512
    assert received["weights_unchanged"] and received["code"]==hashes["replay_prefix_gpu.py"]
    assert all(rp.sha(folder/k)==v for k,v in received["files"].items())
    rp.write(out/"received.json",received)


if __name__=="__main__":
    launch(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
