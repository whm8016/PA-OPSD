"""Archive every return and independently inspect the selected BUPT GPU. Never power off."""
import re,sys,time,datetime
from . import R,DEVICES,read,sha,dump,hidden
from ..dk_teacher128.remote import connect
from ..tutor_loss20 import idle as notice

PORT=21592
UUID=DEVICES[PORT]

def now():return datetime.datetime.now().astimezone().isoformat()

def files(root=R):
    jobs={}
    for path in sorted(root.glob('*/launched.json')):
        job=path.parent
        b=read(path)
        assert UUID in b['command'] and b['remote']=='opsd-bupt/runs/adaptive_'+root.name+'/'+job.name
        assert sha(job/'send.tgz')==b['sha']
        r=read(job/'returned.json')
        assert r['source']==b['remote'] and r['archive']==sha(job/'return.tar')
        assert all(sha(job/k)==h for k,h in r['files'].items())
        bind=read(job/'payload/bind.json')
        assert bind['uuid']==UUID and all(sha(job/'payload'/k)==h for k,h in bind['sha'].items())
        if r['exit']==0:
            ok=job/'verified.json'
        else:
            ok=job/'closed_failure.json'
            fail=read(ok)
            assert fail['failed'] and fail['returned']==sha(job/'returned.json')
            new=root/fail['replacement']
            assert new.parent==root and read(new/'returned.json')['exit']==0 and sha(new/'verified.json')==fail['verified']
        jobs[job.name]=dict(verification=sha(ok),archive=r['archive'],exit=r['exit'],bind=sha(job/'payload/bind.json'))
    assert jobs
    return jobs

def status(ctl):
    s=ctl.ship
    gpu=s.ssh(s.identity()+'nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits').strip()
    uuid,used,load=map(str.strip,gpu.split(','))
    assert uuid==UUID
    q=ctl.queue()
    return dict(at=now(),gpu=gpu,queue=q,idle=int(used)<800 and int(load)==0 and not q)

def main(mode,tag):
    hidden()
    assert mode in ('check','remind','files') and re.fullmatch('idle[0-9]{2}',tag)
    dest=R/tag;dest.mkdir()
    verified=files()
    dump(dest/'artifacts.json',dict(at=now(),jobs=verified,released=False))
    print('integrity',len(verified),flush=True)
    if mode=='files':return
    ctl=connect(R,PORT,UUID)
    a=status(ctl);dump(dest/'first.json',a)
    print(a,flush=True)
    time.sleep(3)
    b=status(ctl);dump(dest/'second.json',b)
    print(b,flush=True)
    idle=a['idle'] and b['idle']
    v=dict(at=now(),port=PORT,uuid=UUID,idle=idle,returned=len(verified),released=False,
           files=sha(dest/'artifacts.json'),notice_requested=mode=='remind' and idle)
    dump(dest/'verified.json',v)
    print(v,flush=True)
    if mode=='remind':
        assert idle and any(k.startswith('recall_fit') and r['exit']==0 for k,r in verified.items())
        # Only call remind after checking for planned work by the other session.
        assert status(ctl)['idle']
        notice.PORT=PORT
        notice.notify(dest)
if __name__=='__main__':main(*sys.argv[1:])
