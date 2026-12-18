"""Use the existing BUPT host, key pin and no-console SSH/SCP transport."""
import ctypes
import json
import re
import subprocess
from pathlib import Path
from ...tutor_claims.transport import PORT, ssh, scp, host
from ...skill_evolution import transfer
from ...tutor_repair.task import digest, read, write
from . import ROOT, PRIOR

GPU = "GPU-df175a1b-ba8e-3456-3838-91acdf131609"
WHERE = "opsd-bupt/runs/" + ROOT.name
MODEL = "$HOME/opsd-bupt/models/qwen2.5-7b-instruct-a09a354"
ADAPTER = "$HOME/opsd-bupt/runs/tutor_lineage_20261216_r1/fit01/result/live3"
PY = "$HOME/opsd-bupt/venv-official-opsd-cu128-20261209/bin/python"


def identity():
    assert PORT == "21647" and host.endswith("@10.160.17.102")
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    assert "CREATE_NO_WINDOW" in Path(transfer.__file__).read_text("utf8")
    return 'set -eu; test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = '+GPU+'; umask 077; '


def run(out):
    assert GPU in read(ROOT/"handshake06/access.json")["out"]
    dest = WHERE+"/"+out.name
    report = ssh(identity()+f"mkdir -p {WHERE};mkdir {dest};cd {dest};" + """
    { hostname; date -Is; nvidia-smi --query-gpu=uuid,name,memory.total,memory.free,driver_version,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv; df -Ph .
    } | tee preflight.log
    """)
    print(report)
    receipt = dict(port=PORT,uuid=GPU,console=int(ctypes.windll.kernel32.GetConsoleWindow()),
                   creationflags=int(subprocess.CREATE_NO_WINDOW),transfer=digest(Path(transfer.__file__)))
    # Verify real child processes from the same launcher, including transfer in both directions.
    scp(str(out/"config.json"), host+":"+dest+"/echo.json")
    scp(host+":"+dest+"/echo.json",str(out/"echo.json"))
    assert digest(out/"echo.json")==digest(out/"config.json")
    write(out/"transport.json",dict(**receipt,roundtrip=True))
    parent=ROOT.parent/"tutor_lineage_20261216_r1/weights01/live3"
    known=read(PRIOR/"autodl01/pin.json")["verified"]
    names=" ".join(sorted(known))
    assert re.fullmatch("[a-z0-9. -_]+",names)
    remote=ssh(identity()+f"""cd {dest}
    (cd {MODEL}; sha256sum {names}) > base.sha
    (cd {ADAPTER}; sha256sum adapter_config.json adapter_model.safetensors) > parent.sha
    {PY} -c 'import torch,transformers,peft,tokenizers,sys;print(sys.version);print(torch.__version__,torch.version.cuda,transformers.__version__,peft.__version__,tokenizers.__version__);print(torch.cuda.get_device_name(),torch.cuda.is_bf16_supported())' > versions.txt
    cat versions.txt; cat parent.sha
    """)
    print(remote)
    for f in ("base.sha","parent.sha","preflight.log","versions.txt"):
        scp(host+":"+dest+"/"+f,str(out/f))
    checks=lambda f:{name:h for h,name in (v.split() for v in (out/f).read_text("utf8").splitlines())}
    assert checks("base.sha")==known and len(known)==9
    assert checks("parent.sha")=={k:digest(parent/k) for k in ("adapter_config.json","adapter_model.safetensors")}
    write(out/"ready.json",dict(**receipt,base=known,parent=checks("parent.sha"),api=0,steps=0))
    print("BUPT preflight passed",len(known))
