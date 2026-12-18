"""Run a single archived stage. Never overwrite a previous run."""
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import shutil
import traceback
from importlib import import_module
from . import HERE, BASE, SEED

def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def write(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")

def launch(stage, label, *args):
    if not (re.fullmatch("[a-z_]+",stage) and re.fullmatch("[a-z0-9_]+",label)):
        raise ValueError("Use stage and distinct lowercase archive name")
    out=BASE/label
    out.mkdir()
    started=stamp()
    meta=dict(stage=stage,args=args,started=started,cwd=os.getcwd(),seed=SEED,api=0,
              python=[sys.executable,platform.python_version()],plan=digest(BASE/"预案.md"))
    code=out/"code"
    code.mkdir()
    files=list(HERE.glob("*.py"))
    if stage=="viewer":
        files.append(HERE/"viewer.html")
    for f in files:
        shutil.copyfile(f,code/f.name)
    meta["code"]={f.name:digest(code/f.name) for f in files}
    write(out/"config.json",meta)
    state=out/"status.json"
    write(state,dict(status="running",started=started))
    env=dict(os.environ,PYTHONHASHSEED="0",PYTHONUTF8="1",PYTHONIOENCODING="utf-8",OMP_NUM_THREADS="1",
             MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="-1",
             HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONPATH=os.path.abspath(".codex_tmp/diagnosis_probe_deps"))
    try:
        command=[sys.executable,"-B","-X","utf8","-u","-m",__package__,"--child",stage,label,*args]
        with (out/"run.log").open("xb") as log:
            rc=subprocess.run(command,env=env,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),
                              stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL).returncode
        result="done" if rc==0 else "failed"
    except BaseException:
        write(state,dict(status="interrupted",start=started,ended=stamp(),message=traceback.format_exc()))
        raise
    write(state,dict(status=result,start=started,ended=stamp(),exit_code=rc,
                     files={p.name:digest(p) for p in out.iterdir() if p.is_file() and p!=state}))
    print(out,result)
    print((out/"run.log").read_text(encoding="utf8",errors="replace")[-1600:])
    return rc

if __name__=="__main__":
    if sys.argv[1]=="--child":
        assert __debug__
        stage,label,*args=sys.argv[2:]
        import_module("."+stage,__package__).run(BASE/label,*args)
    else:
        sys.exit(launch(*sys.argv[1:]))
