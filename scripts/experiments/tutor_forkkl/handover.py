"""Inspect only the verified GPU. Never stop or release an instance automatically."""
import sys,datetime,ctypes,subprocess as sp,time
from pathlib import Path
from ..skill_evolution.transfer import ssh
PORT="21592"
from ..tutor_repair.task import read,write,digest
title='LongTutor 7B 教学反馈与参数更新核查已回传 · 北邮 21592'
def now():return datetime.datetime.now().astimezone().isoformat()
def inspect(o):
    assert PORT=='21592'
    assert o.name=='tutor_forkkl_20261217_r1'
    stages=[x.parent.name for x in sorted(o.glob('fit*/returned.json'))]
    assert stages and all(read(o/k/'returned.json')['sha']==digest(o/k/'return.tar') for k in stages)
    for k in stages:
        if read(o/k/'returned.json')['rc']!='0':continue
        if k=='fit01':
            assert read(o/'recheck_fit01/passed.json')['score']==digest(o/k/'result/score.jsonl')
        else:
            assert read(o/('audit_'+k)/'passed.json')['passed']
            from .pack import unpack,sha,ROOT
            parent=ROOT.read_bytes()
            folder=o/('weights_'+k)
            z=read(folder/'passed.json')
            assert z['parent']==sha(parent)
            for tag,h in z['arms'].items():
                loc=folder/(tag+'.delta.zst')
                assert digest(loc)==h['archive'] and sha(unpack(parent,loc.read_bytes()))==h['model']
    snap=ssh('cd opsd-bupt/runs/'+o.name+';date -Is; sha256sum '+' '.join(k+'/return.tar' for k in stages)+""";echo START
nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
ps -u $USER -o pid=,comm=,args= | awk '$2 ~ /python|bash|torchrun|accelerate|vllm|tmux|screen|nohup/ && $0 !~ /awk/ {print $1,$2}'
if command -v squeue >/dev/null;then squeue -h -u "$(whoami)" -o %i;fi
if command -v atq >/dev/null;then atq;fi
""")
    with (o/'handover.log').open('a',encoding='utf8') as f:print(now(),snap,file=f)
    for k in stages:assert read(o/k/'returned.json')['sha']+'  '+k+'/return.tar' in snap
    lines=snap.strip().split('START\n')[-1].splitlines()
    print(lines[:7],flush=True)
    return len(lines)==1 and lines[0].startswith('GPU-af010b30-c2c9-0001-64e2-2d6e49137f8b,') and int(lines[0].split(',')[1])<800 and int(lines[0].split(',')[2])==0
def main(o,op):
    assert not ctypes.windll.kernel32.GetConsoleWindow() and PORT=='21592' and __debug__
    if op=='show':
        msg='LongTutor 7B 教学反馈与参数更新核查结束，验证与回放产物已回传。刚才检查北邮 21592 空闲，如无后续任务，请在平台执行停止 → 释放资源，并在回收站核对实例。'
        rc=ctypes.windll.user32.MessageBoxW(None,msg,title,0x00040000|0x00010000|0x40)
        write(o/'popup_return.json',dict(time=now(),result=rc))
        return
    assert op in ['check','notify']
    if not inspect(o) or op=='check':return
    assert not (o/'release_notice.json').exists()
    time.sleep(5)
    if not inspect(o):return
    pid=sp.Popen([sys.executable,'-X','utf8','-m',__spec__.name,str(o),'show'],creationflags=sp.CREATE_NO_WINDOW,stdin=sp.DEVNULL,stdout=sp.DEVNULL,stderr=sp.DEVNULL)
    for _ in range(65):
        time.sleep(.15)
        if ctypes.windll.user32.FindWindowW(None,title) or ((o/'popup_return.json').exists() and read(o/'popup_return.json')['result']>0):break
    else:raise RuntimeError('notice failed')
    write(o/'release_notice.json',dict(time=now(),title=title,pid=pid.pid,released='unconfirmed'))
    print('notice verified, release unconfirmed')
if __name__=='__main__':
    if sys.argv[1]=='hidden':
        p=sp.run([sys.executable,'-X','utf8','-m',__spec__.name,*sys.argv[2:]],creationflags=sp.CREATE_NO_WINDOW,capture_output=True)
        print((p.stdout+p.stderr).decode('utf8','replace')[-1000:])
        sys.exit(p.returncode)
    main(Path(sys.argv[1]),sys.argv[2])
