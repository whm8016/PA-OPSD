"""Recover the final *no-update* check under a newly allocated 4090 D. No training or API calls."""
import sys,ctypes
from .common import *
from . import measure, resume,live_test
from unittest.mock import patch

TAG="v4cycle02e4"
PORT=21592
def current(out,resource):
    observed=R/resource
    rec=read(observed/"verified.json")
    assert rec["status"]==sha(observed/"remote.txt")
    assert rec["port"]==PORT and rec["origin"]==sha(R/(TAG+"_formal/verified.json"))
    assert bind(PORT)==rec['prev']
    value=rec["current"]
    assert value.startswith("GPU-") and value in (observed/"remote.txt").read_text("utf8")
    gpu.device=lambda port: value if port==PORT else None
    dump(out/"binding.json",dict(previous=rec["prev"],device=value,port=PORT,receipt=resource,hash=sha(observed/"verified.json")))
    return value

def finish(out,resource):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    check=current(out,resource)
    rec=read(R/(TAG+"_formal")/"verified.json")
    assert rec["adapter"]==sha(R/(TAG+"_formal/result/adapter/adapter_model.safetensors"))
    old=R/(TAG+"_val_gpu")
    assert (R/resource/"remote.txt").read_text("utf8").strip().endswith("absent")
    assert not (old/"progress.log").exists() and not (R/TAG/"verified.json").exists()
    resume.robust_download(out)
    met=measure.measure(out,PORT,"V4",R/(TAG+"_formal/result/adapter"),False)
    assert rec["adapter"]==met["adapter"] and met["receipt"]["updates"]==0 and met["frozen"]
    gpu_folder=R/(out.name+"_gpu")
    c=read(gpu_folder/"config.json")
    assert c["uuid"]==check
    prev=read(old/"config.json")
    assert c["files"]==prev["files"] and c["cmd"]==prev["cmd"] and c["port"]==prev["port"]
    dump(old/"failure_recovery.json",dict(failed=True,reason="Instance was reassigned on the original port before validation started. No job uploaded.",
         replacement=out.name,proof=sha(out/"verified.json"),attestation=sha(R/resource/"verified.json")))
    dump(R/TAG/"verified.json",dict(**met,train_receipt=rec,loss_folder=gpu_folder.name))
    resume.resume_series(R/"v4cycle02")

def writer(out,resource):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    device=current(out,resource)
    resume.robust_download(out)
    with patch.object(live_test,"bind",return_value=device):
        live_test.run(out,PORT,"v4_public")

if __name__=="__main__":
    {"loss":finish,"writer":writer}[sys.argv[2]](Path(sys.argv[1]),sys.argv[3])
