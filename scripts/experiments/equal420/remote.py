"""Queue one audited short batch, then a fresh 420-person update on BUPT."""
import ctypes
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from ..dk_teacher128.remote import connect, parent
from ..study_cards.math_teacher.ship import launch as queued
from .prepare import GPU, PORT, RUN, read, sha, write
from .verify import verify


def access():
    from ..dk_teacher128 import hidden
    hidden()
    base_run = subprocess.run
    calls = []
    def guard(command, *args, **kwargs):
        kind = Path(command[0]).stem.lower()
        if kind in ("ssh","scp"):
            assert kwargs["creationflags"] & subprocess.CREATE_NO_WINDOW
            assert not ctypes.windll.kernel32.GetConsoleWindow()
            calls.append(kind)
        return base_run(command,*args,**kwargs)
    with patch.object(subprocess,"run",guard):
        controller = connect(RUN,PORT,GPU)
    assert set(calls)=={"ssh","scp"}
    if not (RUN/"access.json").exists():
        write(RUN/"access.json",dict(port=PORT,gpu=GPU,programs=calls,hidden=True))
    return controller


def stage(controller, tag, mode, previous=None):
    ship = controller.ship
    folder = RUN / tag
    if not (folder/"launched.json").exists():
        payload = folder / "payload"
        payload.mkdir(parents=True)
        source = RUN / "equal420.tgz"
        plan = read(RUN / "plan.json")
        assert sha(source) == plan["package_sha"]
        shutil.copyfile(source, payload / "equal420.tgz")
        (payload/"stage.sh").write_text(
            '#!/usr/bin/env bash\nset -euo pipefail\n'
            f'echo "{plan["package_sha"]}  equal420.tgz" | sha256sum -c -\n'
            'tar xzf equal420.tgz\n'
            f'sha256sum "{parent}/adapter_model.safetensors"\n'
            'nvidia-smi --query-gpu=uuid,name,memory.free,driver_version --format=csv\n'
            f'{ship.PY} -c "import torch,transformers,peft; print(torch.__version__,torch.version.cuda,transformers.__version__,peft.__version__)"\n'
            'unset CUBLAS_WORKSPACE_CONFIG TRANSFORMERS_OFFLINE OMP_NUM_THREADS MKL_NUM_THREADS PYTHONHASHSEED\n'
            'export OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD"\n'
            f'{ship.PY} -u -m scripts.experiments.study_cards.grounded_opd.run '
            f'--parent "{parent}" --model "{ship.MODEL}" --pin pin --inputs inputs --arm uniform --mode {mode} --out result'
            + (f' --previous "../{previous}/result"' if previous else '') + '\n',
            encoding="utf8",newline="\n")
        assert queued(folder, payload, "bash stage.sh", 10800 if previous else 1800,wait_card=GPU)==ship.WHERE+"/"+tag
    dest=read(folder/"launched.json")["remote"]
    assert dest==ship.WHERE+"/"+tag
    print("launched",tag,dest,flush=True)
    if not (folder/"returned.json").exists():
        ship.collect(folder,dest,25500)
    return verify(folder,mode)


def run(smoke="smoke01", formal="fit01"):
    if any(not name.isascii() or not name.isalnum() for name in (smoke,formal)):
        raise ValueError((smoke,formal))
    controller = access()
    stage(controller,smoke,"smoke")
    stage(controller,formal,"formal",smoke)
    from .score import score
    score(formal)


if __name__=="__main__":
    run(*sys.argv[1:])
