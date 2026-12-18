"""Independent receipt and queue check before BUPT handoff. Never stop the host."""
import ctypes,re,subprocess as sp,sys,time
from .transport import WHERE
from ..math_teacher import handoff as prior
from .io import sha,use,rows,read,write,lines
from . import ROOT

def collect():
    runs={};entries=[]
    launched={p.parent.name for p in ROOT.glob('*/launched.json')}
    for p in sorted(ROOT.glob('*/returned.json')):
        local=p.parent.name
        receipt=read(use(local,'returned.json'))
        folder=read(use(local,'launched.json'))['remote']
        name=folder.split('/')[-1]
        assert folder.endswith(WHERE+'/'+name) and name not in runs and re.fullmatch('[a-z0-9_]+',name)
        assert receipt['exit']==0 and receipt['archive']==sha(use(local,'return.tar'))
        assert int(use(local,'remote.exitcode').read_text().strip())==0
        assert all(sha(p.parent/f)==v for f,v in receipt['files'].items())
        assert read(p.parent/'result/status.json')['status']=='done'
        assert read(p.parent/'result/done.json')['api']==0
        if local!=name:
            assert receipt['recovered']==name and sha(ROOT/name/'return.tar')==receipt['archive']
            assert receipt['original']==sha(ROOT/name/'status.json')
            launched.remove(name)
        launched.remove(local)
        runs[name]=receipt['archive']
        entries.append(dict(local=local,remote=name,sha=runs[name],files=len(receipt['files'])))
    assert not launched,launched
    assert len(runs)>16
    return runs,entries

def run(out,mode,*results):
    assert mode in ('local','inspect','inform','first')
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    runs,entries=collect()
    lines(out/'samples.jsonl',entries)
    state=dict(time=prior.now(),idle=None,release='unconfirmed',notice=False,remote=runs,api=0)
    if mode!='local':
        prior.WHERE=WHERE
        if mode in ('inform','first'):
            assert len(results)>=2
            state['results']={x:sha(use(x,'checks.json')) for x in results}
        state['idle']=prior.check(out,runs)
        if state['idle']:
            time.sleep(6)
            state['idle']=prior.check(out,runs)
        if mode in ('inform','first') and state['idle']:
            msg='LongTutor 两代训练、留出复测和逐题记录均已回传核验。北邮 21647 显卡、后台任务与队列连续两次检查为空闲。余下分析在本机完成。请到北邮平台执行 停止 → 释放资源，并在回收站核对实例。'
            title='北邮 21647 空闲，LongTutor 训练与核对已结束'
            if mode=='first':
                assert 'training01' in results and 'first_score01' in results
                msg='两代训练权重和第一代留出评测已回传核验。二代评测等后续批次暂停。北邮 21647 显卡、后台任务与队列连续两次检查为空闲。请到北邮平台执行 停止 → 释放资源，并在回收站核对实例。'
                title='北邮 21647 空闲，已暂停后续评测'
            code='import ctypes,sys; assert not ctypes.windll.kernel32.GetConsoleWindow(); ctypes.windll.user32.MessageBoxW(None,sys.argv[1],sys.argv[2],0x00010000)'
            child=sp.Popen([sys.executable,'-B','-X','utf8','-c',code,msg,title],creationflags=sp.CREATE_NO_WINDOW,
                    stdin=sp.DEVNULL,stdout=sp.DEVNULL,stderr=sp.DEVNULL)
            for _ in range(65):
                if ctypes.windll.user32.FindWindowW(None,title):
                    state.update(notice=True,pid=child.pid,title=title)
                    break
                time.sleep(.15)
    write(out/'result.json',state)
    print(len(runs),state['idle'],state['notice'])
