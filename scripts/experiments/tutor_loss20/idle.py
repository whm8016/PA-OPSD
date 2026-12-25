"""Read-only GPU/queue checks and an explicit local reminder. No platform control."""
import ctypes
import os
from pathlib import Path
import re
import sys
import threading
import time
from . import PORT,UUID,NEXT,R,O,read,sha,dump,hidden
from .remote import now,bind,queue
from .batch import LANES


def artifacts():
    out={}
    for root in [R]+[O/("tutor_"+v+"20_20261220_r1") for v in LANES.values()]:
        for path in sorted(root.glob("*/launched.json")):
            job=path.parent
            entry=read(path)
            if UUID not in entry["command"]:
                continue
            ret=read(job/"returned.json")
            assert ret["source"]==entry["remote"]=="opsd-bupt/runs/"+root.name+"/"+job.name
            assert sha(job/"send.tgz")==entry["sha"]
            assert sha(job/"return.tar")==ret["archive"]
            assert all(sha(job/k)==h for k,h in ret["files"].items())
            assert all(sha(job/"payload"/k)==h for k,h in read(job/"payload/bind.json")["sha"].items())
            if (job/"device.json").exists():
                dev=read(job/"device.json")
                assert dev["port"]==PORT and dev["uuid"]==UUID
            if (job/"verified.json").exists():
                assert ret["exit"]==0
                evidence=sha(job/"verified.json")
            else:
                # A failed attempt must have its own explicit failure and rerun receipt.
                failure=read(job/"closed_failure.json")
                other=root/failure["replacement"]
                assert failure["failed"] and failure["returned"]==sha(job/"returned.json")
                assert other.parent==root and read(other/"returned.json")["exit"]==0
                assert sha(other/"verified.json")==failure["verified"]
                evidence=sha(job/"closed_failure.json")
            out[entry["remote"]]=dict(returned=sha(job/"returned.json"),evidence=evidence,exit=ret["exit"])
    assert out
    if PORT==21592:
        pair=read(NEXT/"formal_pair.json")
        assert pair==read(R/"access02/handoff.json")["verified_artifacts"]
        for k,stage in pair["tags"].items():
            assert pair["sha"][k]==sha(NEXT/stage/"verified.json")
            ok=read(NEXT/stage/"returned.json")
            assert ok["exit"]==0 and sha(NEXT/stage/"return.tar")==ok["archive"]
            assert all(sha(NEXT/stage/name)==v for name,v in ok["files"].items())
    return out


def snapshot():
    ship=bind()
    cmd="nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits"
    status=ship.ssh(ship.identity()+cmd).strip()
    q=queue()
    name,mem,util=map(str.strip,status.split(","))
    assert name==UUID
    return dict(at=now(),gpu=status,queue=q,idle=not q and int(mem)<800 and int(util)==0)


def visible_window(folder,title):
    u=ctypes.windll.user32
    u.FindWindowW.restype=ctypes.c_void_p
    u.GetWindowThreadProcessId.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong)]
    u.IsWindowVisible.argtypes=[ctypes.c_void_p]
    for _ in range(100):
        h=u.FindWindowW(None,title)
        if h and u.IsWindowVisible(h):
            pid=ctypes.c_ulong()
            u.GetWindowThreadProcessId(h,ctypes.byref(pid))
            if pid.value==os.getpid():
                dump(folder/"visible.json",dict(pid=pid.value,seen_at=now(),visible=True,released=False))
                return
        if (folder/"ack.json").exists():
            return
        time.sleep(.1)
    dump(folder/"unconfirmed.json",dict(visible=False,released=False,at=now()))


def notify(folder):
    title=f"OPSD · 北邮 {PORT} 已空闲"
    text=(f"北邮 {PORT} 的 LongTutor 作业已全部回传并核验。显卡、后台任务和队列均为空。"
          f"\n\n请在北邮平台对 {PORT} 执行“停止 → 释放资源”，然后在回收站核对。"
          "\n\n本提示只对应这一台。关闭提示不会释放资源。")
    dump(folder/"requested.json",dict(at=now(),port=PORT,title=title,message=text,released=False))
    see=threading.Thread(target=visible_window,args=(folder,title))
    see.start()
    ans=ctypes.windll.user32.MessageBoxW(None,text,title,0x00010040)
    dump(folder/"ack.json",dict(code=ans,at=now(),released=False))
    see.join()
    assert ans


def main():
    hidden()
    cmd,tag=sys.argv[1:]
    assert cmd in ("check","remind","files") and re.fullmatch(r"idle[0-9_]+",tag)
    dest=R/tag
    dest.mkdir()
    rec=artifacts()
    dump(dest/"artifacts.json",dict(port=PORT,uuid=UUID,files=rec,at=now(),released=False))
    print("validated",PORT,len(rec))
    if cmd=="files":
        return
    one=snapshot()
    dump(dest/"first.json",one)
    print(one)
    assert one["idle"]
    two=snapshot()
    dump(dest/"second.json",two)
    print(two)
    assert two["idle"]
    dump(dest/"verified.json",dict(checked=now(),port=PORT,uuid=UUID,jobs=len(rec),idle=True,released=False))
    if cmd=="remind":
        notify(dest)

if __name__=="__main__":main()
