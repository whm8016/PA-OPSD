"""Package a reviewed stage, launch once, poll and checksum the archive. Never powers off."""
from pathlib import Path
import re
import shutil
import tarfile
import time
from datetime import datetime
from . import ROOT, PRIOR
from .access import identity, ssh, scp, host, WHERE, PY, MODEL, ADAPTER
from ...tutor_repair.task import digest, read, write, rows, add


def pin(directory, filename):
    folder=ROOT/directory
    cfg=read(folder/"status.json")
    assert cfg["status"]=="done" and cfg["files"][filename]==digest(folder/filename)
    return folder/filename


def pack(out, mode, panel, access, pilot=None):
    pre=read(pin(access,"ready.json"))
    source=read(pin(panel,"manifest.json"))
    assert source["plan"]==digest(ROOT/"预案.md") and pre["base"]==source["base"]["verified"]
    assert source["parent"]==pre["parent"]["adapter_model.safetensors"]
    if "quote" in source:
        assert source["quote"]==digest(ROOT/"旧题摘录预案.md")
        assert source["sizes"][mode]["n"]==(20 if mode=="pilot" else 560)
    if "feedback" in source:
        assert source["feedback"]==digest(ROOT/"第一轮后经验方案.md")
    if mode=="rest":
        ok=read(pin(pilot,"verified.json"))
        assert ok["n"]==20 and ok["base"]==pre["base"] and ok["teacher"]==pre["parent"]
        assert ok["worker"]==digest(out/"code"/"forward.py")
        assert ok["panel"]==digest(ROOT/panel/"manifest.json")
    assert mode in ("pilot","rest")
    p=out/"payload"
    p.mkdir()
    for f,new in ((pin(access,"base.sha"),"base.sha"),(pin(panel,mode+".jsonl"),"tasks.jsonl"),
                  (out/"code"/"forward.py","forward.py"),(PRIOR/"autodl01/gpu.py","gpu.py")):
        shutil.copyfile(f,p/new)
    assert digest(p/"gpu.py")==read(PRIOR/"autodl01/inputs.json")["worker"]
    write(p/"pin.json",source["base"])
    tensor_sha=read(PRIOR/"autodl01/pilot01/freeze.json")["sha"]
    write(p/"bind.json",dict(mode=mode,files={f.name:digest(f) for f in p.iterdir()},tensor_sha=tensor_sha,
         teacher=pre["parent"], panel=digest(ROOT/panel/"manifest.json"), plan=source["plan"],
         arms=source["arms"],feedback=source.get("feedback"),quote=source.get("quote")))
    return p, f'{PY} -u forward.py {mode} {MODEL} {ADAPTER}'


def launch(out,payload,cmd,limit,*,wait_card=None):
    assert re.fullmatch(r"[a-z0-9_]+",out.name)
    dest=WHERE+"/"+out.name
    script="""#!/usr/bin/env bash
set -euo pipefail
umask 077
export AUTO_POWEROFF=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONUTF8=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec 9>"$HOME/opsd-bupt/runs/.math_teacher_1218.lock"
flock -n 9 || { echo 97 >exitcode; exit 97; }
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || { echo 98 >exitcode; exit 98; }
rc=0
timeout -k 30s """+str(limit)+"s "+cmd+""" || rc=$?
printf '%s\\n' "$rc" > code.txt
if test -d result; then
  find result -type f -print0 | sort -z | xargs -0 sha256sum > result.sha
  tar -cf return.tar result result.sha code.txt
  sha256sum return.tar > return.sha
fi
mv code.txt exitcode
"""
    if wait_card:
        assert re.fullmatch(r"GPU-[0-9a-f-]{36}", wait_card)
        queue=f'''exec 8>"$HOME/opsd-bupt/runs/.math_teacher_1218_{wait_card}.lock"
echo queued; date -Is
flock -w 14400 8 || {{ echo 96 >exitcode; exit 96; }}
exec 7>"$HOME/opsd-bupt/experiment-{wait_card}.lock"
flock -w 120 7 || {{ echo 96 >exitcode; exit 96; }}
echo acquired; date -Is
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{wait_card}" || {{ echo 99 >exitcode; exit 99; }}
test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 21400 || {{ echo 98 >exitcode; exit 98; }}
'''
        script=script.replace('exec 9>',queue+'exec 9>')
    (payload/"launch.sh").write_text(script,encoding="utf8",newline="\n")
    tar=out/"send.tgz"
    with tarfile.open(tar,"x:gz") as t:
        for f in sorted(payload.iterdir()):
            assert f.is_file()
            t.add(f,arcname=f.name)
    stamp=identity()
    precheck="" if wait_card else """test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 21400
    """
    info=ssh(stamp+precheck+f"""mkdir {dest};date -Is; nvidia-smi --query-gpu=name,memory.free --format=csv""")
    print(info)
    scp(str(tar),host+":"+dest+"/send.tgz")
    result=ssh(stamp+f"""cd {dest}
    echo '{digest(tar)}  send.tgz' | sha256sum -c -
    tar xzf send.tgz
    nohup bash launch.sh >run.log 2>&1 </dev/null & pid=$!
    echo "$pid" > pid
    echo "$pid" """)
    print(result)
    write(out/"launched.json",dict(remote=dest,sha=digest(tar),receipt=result,command=cmd,timeout=limit))
    return dest


def collect(out,dest,limit):
    assert re.fullmatch(WHERE+"/[a-z0-9_]+",dest)
    start=time.monotonic()
    while time.monotonic()-start<limit+180:
        try:
            reply=ssh(identity()+f"""cd {dest};date -Is;tail -c 400 run.log || true
            if test -f exitcode;then echo;cat return.sha 2>/dev/null || true;echo EXIT=$(cat exitcode);else echo ACTIVE;fi""")
        except RuntimeError as ex:
            reply=str(ex)[-320:]
        add(out/"polls.jsonl",dict(time=datetime.now().astimezone().isoformat(),reply=reply))
        found=re.search(r"EXIT=(\d+)",reply)
        if found:
            break
        time.sleep(12)
    else:
        raise TimeoutError(dest)
    for name in ("run.log","exitcode"):
        scp(host+":"+dest+"/"+name,str(out/("remote."+name)))
    if "return.tar" not in reply:
        raise RuntimeError(reply)
    ok=re.search(r"([0-9a-f]{64})  return.tar",reply)[1]
    path=out/"return.tar"
    scp(host+":"+dest+"/return.tar",str(path))
    assert digest(path)==ok
    with tarfile.open(path,"r") as archive:
        assert all((m.name in ("result","result.sha","code.txt") or m.name.startswith("result/"))
                   and (m.isfile() or m.isdir()) and ".." not in m.name and "\\" not in m.name
                   for m in archive.getmembers())
        archive.extractall(out,filter="data")
    sums={n:h for h,n in (x.split() for x in (out/"result.sha").read_text("utf8").splitlines())}
    assert sums=={f.relative_to(out).as_posix():digest(f) for f in (out/"result").rglob("*") if f.is_file()}
    write(out/"returned.json",dict(source=dest,archive=ok,files=sums,exit=int(found[1])))
    print(reply[-450:])
    assert int(found[1])==0 and (out/"code.txt").read_text().strip()=="0"


def run(out,mode,panel,access,pilot=None):
    payload,cmd=pack(out,mode,panel,access,pilot)
    dest=launch(out,payload,cmd,2400)
    collect(out,dest,2400)
