"""Recheck returned stages and idle status. The BUPT web controls belong to the user."""
import ctypes
import re
import time
import subprocess as sp
import sys
from datetime import datetime
from .access import identity, WHERE, GPU, ssh
from .ship import pin
from ...tutor_repair.task import read, write, digest, add
TITLE="LongTutor 材料已回传，北邮 21647 空闲"
def now():
    return datetime.now().astimezone().isoformat()
def recovered(out,runs):
    archives={}
    assert runs and len(runs)==len(set(runs))
    for name in runs:
        assert re.fullmatch("[a-z0-9_]+",name)
        folder=out.parent/name
        st=read(folder/"status.json")
        packet=read(folder/"returned.json")
        assert digest(folder/"returned.json")==st["files"]["returned.json"]
        assert packet["archive"]==digest(folder/"return.tar")==st["files"]["return.tar"]
        assert all(digest(folder/f)==h for f,h in packet["files"].items())
        assert int((folder/"remote.exitcode").read_text("utf8").strip())==packet["exit"]
        verification=out.parent/("verify_"+name)
        if st["status"]=="failed":
            assert packet["exit"]!=0 and read(folder/"result/status.json")["status"]=="failed"
            category="failed"
        else:
            assert packet["exit"]==0 and st["status"]=="done"
            if read(verification/"status.json")["status"]=="failed":
                category="rejected"
            else:
                v=read(pin("verify_"+name,"verified.json"))
                if name.startswith("probe_"):
                    assert v["sha"]==digest(folder/"result/raw.jsonl")
                else:
                    assert v["archive"]==packet["archive"]
                category="verified"
        archives[name]=packet["archive"]
        add(out/"samples.jsonl",dict(stage=name,sha=archives[name],files=len(packet["files"]),outcome=category))
    return archives

def check(out,runs):
    cmd="cd "+WHERE+";date -Is; sha256sum "+" ".join(k+"/return.tar" for k in runs)+"""
    echo START
    nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
    ps -u "$USER" -o pid=,comm=,args= | awk '$2 ~ /python|bash|torchrun|accelerate|vllm|tmux|screen|nohup/ && $0 !~ /awk/ {print $1,$2}'
    if command -v squeue >/dev/null;then squeue -h -u "$(whoami)" -o %i;fi
    if command -v atq >/dev/null;then atq;fi
    """
    snapshot=ssh(identity()+cmd)
    add(out/"checks.jsonl",dict(time=now(),status=snapshot))
    for name in runs:
        assert runs[name]+"  "+name+"/return.tar" in snapshot
    left=snapshot.strip().split("START\n")[-1].strip().splitlines()
    print(left,flush=True)
    return len(left)==1 and left[0].startswith(GPU+",") and int(left[0].split(",")[1])<100 and int(left[0].split(",")[2])==0

def run(out,mode,*stages):
    assert mode in ("inspect","inform","final")
    if mode=="final":
        assert not stages
        stages=sorted(p.parent.name for p in out.parent.glob("*/return.tar"))
        assert len(stages)>=17
        for generation in ("first","second"):
            assert any(s.startswith("deploy_"+generation) and
                  (out.parent/("verify_"+s)/"verified.json").is_file() for s in stages)
    archives=recovered(out,stages)
    if not check(out,archives):
        write(out/"result.json",dict(idle=False,release="unconfirmed",notice=False))
        return
    time.sleep(6)
    if not check(out,archives):
        write(out/"result.json",dict(idle=False,release="unconfirmed",notice=False))
        return
    msg="LongTutor 零更新生成已回传核验，未启动后续训练。北邮 21647 刚才检查为空闲。如暂时不用，请在北邮平台执行 停止 → 释放资源，并在回收站核对实例。"
    state=dict(time=now(),idle=True,release="unconfirmed",notice=False,stages=stages)
    title=TITLE
    if mode=="final":
        title="LongTutor 两代小样本训练与复测已回传，北邮 21647 空闲"
        msg="两代训练及无备课提示复测均已回传核验。北邮 21647 显卡、作业和队列刚才两次检查均为空闲，余下读稿分析在本机完成。如暂时不用，请在北邮平台执行 停止 → 释放资源，并在回收站核对实例。"
    if mode in ("inform","final"):
        assert not ctypes.windll.kernel32.GetConsoleWindow()
        code="import ctypes,sys; assert not ctypes.windll.kernel32.GetConsoleWindow(); ctypes.windll.user32.MessageBoxW(None, sys.argv[1], sys.argv[2], 0x00010000)"
        p=sp.Popen([sys.executable,"-B","-X","utf8","-c",code,msg,title],creationflags=sp.CREATE_NO_WINDOW,
                   stdin=sp.DEVNULL,stdout=sp.DEVNULL,stderr=sp.DEVNULL)
        for _ in range(65):
            if ctypes.windll.user32.FindWindowW(None,title):
                state.update(notice=True,pid=p.pid,title=title)
                break
            time.sleep(.15)
    write(out/"result.json",state)
    print(state)
