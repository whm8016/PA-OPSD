"""Verify every payload and retained result. Notify once if the whole shared GPU is idle."""
import ctypes, re, subprocess as sp, sys, time
from .common import ROOT, read, sha, use, lines, write
from .access import snapshot, ssh, identity, WHERE, GPU

def inventory():
    result=[]
    for f in sorted(ROOT.glob('*/launched.json')):
        path=f.parent
        name=path.name
        assert re.fullmatch('[A-Za-z0-9_]+',name)
        status=read(path/'status.json')
        assert status['status'] in ('failed','done')
        remote=WHERE+'/'+name
        assert read(f)['remote']==remote
        code=int((path/'remote.exitcode').read_text('utf8'))
        assert (code==0)==(status['status']=='done'), name
        archive=None
        if code==97:
            assert name=='focusj_probe01' and not (path/'return.tar').exists()
        else:
            receipt=read(path/'returned.json')
            assert receipt['source']==remote and receipt['exit']==code
            archive=sha(path/'return.tar')
            assert archive==receipt['archive']==status['files']['return.tar'],name
            for k,h in receipt['files'].items():
                assert sha(path/k)==h,name
        result.append(dict(stage=name,return_archive=archive,exit=code))
    assert {z['stage'] for z in result if z['exit']}=={'focusj_probe01','base_pilot01','probe_pilot02'}
    assert len(result)>=73
    return result

def alert():
    title='北邮 21647 空闲，LongTutor 第三路已回传'
    msg=('第三路两代训练、数学材料对照和完整步骤复核均已回传，文件校验通过。显卡、后台任务和队列连续两次空闲。'
         '余下工作在本机完成。请到北邮平台执行 停止 → 释放资源，并在回收站核对实例。')
    code='import ctypes,sys; assert not ctypes.windll.kernel32.GetConsoleWindow(); ctypes.windll.user32.MessageBoxW(None,sys.argv[1],sys.argv[2],0x00010000)'
    child=sp.Popen([sys.executable,'-B','-X','utf8','-c',code,msg,title],creationflags=sp.CREATE_NO_WINDOW,
        stdin=sp.DEVNULL,stdout=sp.DEVNULL,stderr=sp.DEVNULL)
    for _ in range(65):
        if ctypes.windll.user32.FindWindowW(None,title):
            return dict(notice=True,title=title,pid=child.pid)
        if child.poll() is not None:break
        time.sleep(.15)
    return dict(notice=False)

def run(out,stage,action):
    assert action in ('inspect','inform')
    cert=read(use(stage,'verified.json'))
    assert cert['ok'] and cert['mode']=='full' and cert['n']==2108 and cert['reference']==124 and cert['pilot_exact']==68
    assert cert['steps']==cert['api']==0 and cert['terms']==98277
    runs=inventory()
    lines(out/'samples.jsonl',runs)
    expected={r['stage']+'/return.tar':r['return_archive'] for r in runs if r['return_archive']}
    remote=ssh(identity()+f'cd "$HOME/{WHERE}" && sha256sum -- '+' '.join(expected))
    found={path:h for h,path in (x.split() for x in remote.strip().splitlines())}
    write(out/'remote_hashes.json',found)
    assert found==expected
    checks=[snapshot()]
    if checks[0]['idle']:
        time.sleep(6)
        checks.append(snapshot())
    lines(out/'checks.jsonl',checks)
    state=dict(uuid=GPU,port=21647,verified=len(expected),launched=len(runs),failures=sum(x['exit']!=0 for x in runs),
          idle=len(checks)==2 and all(x['idle'] for x in checks),notice=False,released='unconfirmed',steps=0,api=0)
    if action=='inform' and state['idle']:
        assert not any(read(x).get('notice') for x in ROOT.glob('handover*/result.json'))
        state.update(alert())
    write(out/'result.json',state)
    print(state)
