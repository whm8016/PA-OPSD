"""Local return verification and one explicitly requested notification. No SSH or platform actions."""
from . import R,PORT,GPU,read,sha,dump,hidden
from .plan import verify,SPECS
from ..grounded42 import idle as archive
from unittest.mock import patch
from ..tutor_loss20 import idle as notice
from datetime import datetime
import sys,re

def clear(sample):
    parts=sample['info'].strip().splitlines()
    if sample['queue'].strip() or len(parts)!=2:return False
    uuid,name,used,free,percent=map(str.strip,parts[1].split(','))
    return uuid==GPU and int(used)<800 and int(free)>22500 and int(percent)==0

def run(op,tag,*checks):
    hidden();verify()
    assert op in ('verify','notice') and re.fullmatch('idle[a-z0-9_]+',tag)
    dest=R/tag
    if op=='verify':
        dest.mkdir()
        plan=read(R/'plan.json')['definition']
        assert (PORT,GPU)==(plan['port'],plan['device'])
        for f in R.glob('*/launched.json'):
            dev=read(f.parent/'device.json')
            assert dev['uuid']==GPU and dev['bind']==sha(f.parent/'payload/bind.json')
            assert dev['info'].splitlines()[1].split(',')[0]==GPU
        # The shared verifier defaults to an older rental at this port.
        # Bind its complete set of checks to the frozen device in this run.
        with patch.object(archive,'UUID',plan['device']):
            jobs=archive.files(R)
        if R.name=='core26_20261221_r2':
            from .baselines import validate as baseline
            for arm in ('raw','b0'):
                for stage in ('short','full'):
                    name=arm+'_'+stage+'01'
                    job=R/name
                    v=baseline(job)
                    assert v==read(job/'verified.json') and v['reused'] and name not in jobs
                    jobs[name]=dict(verification=sha(job/'verified.json'),reused=True,original=v['receipt'],
                                    reuse_proof=sha(job/'reuse.json'),exit=0)
        stamps={}
        for phase in ('full','short'):
            group=R/(phase+'_check01')/'verified.json'
            m=read(group)
            assert m['mode']==phase and set(m['runs'])==set(SPECS)
            assert m['plan']==sha(R/'plan.json') and m['matched']==(128 if phase=='full' else 4)
            for name,run in m['runs'].items():
                assert jobs[run]['verification']==m['artifacts'][name]
            stamps[phase]=sha(group)
        for name in ('p0_short01','p0_full01'):
            assert jobs[name]['exit']==0
        dump(dest/'artifacts.json',dict(port=PORT,uuid=GPU,checks=stamps,jobs=jobs,released=False))
        print('all returns',len(jobs),flush=True)
        return
    v=read(dest/'artifacts.json')
    assert v['port']==PORT and v['uuid']==GPU and not v['released']
    assert all(sha(R/t/'verified.json')==m['verification'] for t,m in v['jobs'].items())
    assert len(checks)==len(set(checks))==2 and all(re.fullmatch('idle[a-z0-9_]+',x) for x in checks)
    assert not (dest/'requested.json').exists() and not (dest/'verified.json').exists()
    s=[read(R/t/'status.json') for t in checks]
    times=[datetime.fromisoformat(d['time']) for d in s]
    assert times[0]<times[1] and all(clear(x) for x in s)
    assert 0<=(datetime.now().astimezone()-times[1]).total_seconds()<90
    dump(dest/'verified.json',dict(port=PORT,uuid=GPU,archive=sha(dest/'artifacts.json'),
        snapshots=dict(zip(checks,s)),idle=True,released=False))
    notice.PORT=PORT
    notice.notify(dest)
if __name__=='__main__':run(*sys.argv[1:])
