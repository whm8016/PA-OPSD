"""Optional headless GPU entry point for one pinned, idle BUPT lane."""
import sys
from pathlib import Path
from .dispatch import init, PARENT, B, SRC, HERE, ENV, gpu, read, sha, dump
from .natural_probe import FIT, WEIGHT, CONFIG


def launch(out,port,mode="cache"):
    assert mode in ("cache","full")
    root,uuid = init(out,port)
    assert read(root/"access02/status.json")[str(port)]["device"] == uuid
    fit = root/"materials03/fit.jsonl"
    assert sha(fit) == FIT
    pkg = B/"teachcheck_20261221_r1/c_full01/payload/code.zip"
    files = {"fit.jsonl":fit, "code.zip":pkg, "base_verification.json":SRC/"base_verification.json",
             "probe.py":HERE/"probe.py", "natural_probe.py":HERE/"natural_probe.py"}
    hashes = {n:sha(p) for n,p in files.items()}
    older = read(root/"probeE01_gpu/config.json")["files"]
    assert all(hashes[n]==h for n,h in older.items())
    assert sha(pkg) == read(pkg.parent/"bind.json")["sha"]["code.zip"]
    dump(out/"plan.json",dict(mode=mode,adapter=WEIGHT,config=CONFIG,port=port,uuid=uuid,
         files=hashes,entry=sha(Path(__file__)),updates=0,api=0,students=128,events=450,arms="BCDE"))
    cmd=f"""{gpu.PY} -B -m zipfile -e code.zip .
{ENV}{gpu.PY} -B -u natural_probe.py --base {gpu.BASE} --adapter {PARENT} --pin . --fit fit.jsonl --out result --mode {mode}"""
    result=gpu.launch(port,out.name+"_gpu",files,cmd)
    receipt=read(result/"done.json")
    assert receipt["adapter"]==WEIGHT and receipt["fit"]==FIT and receipt["updates"]==receipt["api"]==0
    assert receipt["scored"]==1800 and receipt["script"]==hashes["natural_probe.py"]
    assert all(sha(result/n)==h for n,h in receipt["files"].items())
    dump(out/"received.json",receipt)


if __name__=="__main__":
    launch(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
