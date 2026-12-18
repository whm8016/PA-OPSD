"""Run a hidden, offline, single-stage worker and keep its inputs, log and status."""
import ctypes
from datetime import datetime
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import traceback
from . import DIR, ROOT


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(file,obj):
    file.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def stage_folder(name):
    # Optional space relief for this experiment. No changes to existing folders.
    path=ROOT/name
    if os.name=='nt' and (ROOT/'local_storage.json').is_file():
        spec=json.loads((ROOT/'local_storage.json').read_text('utf8'))
        if spec.get('new_stages')=='localappdata':
            parent=Path(os.environ['LOCALAPPDATA'])/'OPSD'/ROOT
            assert parent.is_dir() and parent.resolve().drive.lower()=='c:'
            dest=parent/name
            assert not os.path.lexists(path)
            dest.mkdir()
            env=dict(os.environ,OPSD_LINK=str(path.absolute()),OPSD_DEST=str(dest.absolute()))
            sp.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',
                "$ErrorActionPreference='Stop'; New-Item -ItemType Junction -Path $env:OPSD_LINK -Target $env:OPSD_DEST | Out-Null"],
                creationflags=sp.CREATE_NO_WINDOW,env=env,check=True)
            assert path.is_junction() and path.samefile(dest)
            return path
    path.mkdir()
    return path


def launch(module, name, *args):
    assert re.fullmatch("[a-z_]+", module) and re.fullmatch("[a-z0-9_]+", name)
    out=stage_folder(name)
    src=out/"code"
    src.mkdir()
    for f in DIR.iterdir():
        if f.suffix in (".py",".sh",".html",".tsv",".csv"):
            shutil.copyfile(f,src/f.name)
    save(out/"config.json",dict(module=module,args=args,started=now(),api=0,python=sys.version,
         plans={p.name:sha(p) for p in ROOT.glob("*.md")},
         code={p.name:sha(p) for p in src.iterdir()}))
    save(out/"status.json",dict(status="running",time=now()))
    env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1",
             PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8", PYTHONUTF8="1",
             HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
             OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
             PYTHONPATH=str(Path(".codex_tmp/diagnosis_probe_deps").resolve()))
    rc=1
    with (out/"run.log").open("xb") as fp:
        try:
            rc=sp.run([sys.executable,"-B","-X","utf8","-u","-m",__package__,"--child",module,name,*args],
                    creationflags=getattr(sp,"CREATE_NO_WINDOW",0),env=env,stdin=sp.DEVNULL,stdout=fp,stderr=sp.STDOUT).returncode
        except BaseException:
            fp.write(traceback.format_exc().encode())
    save(out/"status.json",dict(status="failed" if rc else "done",code=rc,finish=now(),
          files={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!="status.json"}))
    print(name,rc,(out/"run.log").read_text("utf8",errors="replace")[-1100:])
    return rc


if __name__=="__main__":
    if sys.argv[1]=="--child":
        assert __debug__ and (sys.platform!="win32" or not ctypes.windll.kernel32.GetConsoleWindow())
        m,name,*args=sys.argv[2:]
        import_module("."+m,__package__).run(ROOT/name,*args)
    else:
        sys.exit(launch(*sys.argv[1:]))
