"""Recheck old and replacement device archives, then use the existing project idle checks."""
import sys
from unittest.mock import patch
from . import R,read,sha,hidden
from . import resume,idle


def one(job):
    epoch=resume.validate_lineage(job)
    launch=read(job/'launched.json')
    binder=job/'payload/bind.json'
    plan=read(binder)
    assert epoch==plan['uuid']
    assert all(sha(job/'payload'/p)==s for p,s in plan['sha'].items())
    if (job/'device.json').exists():
        device=read(job/'device.json')
        assert device['uuid']==epoch and device['port']==resume.PORT and device['bind']==sha(binder)
        if 'preflight' in device:
            found=[f for f in R.glob('line[0-9][0-9]/verified.json') if sha(f)==device['preflight']]
            assert len(found)==1
            check=read(found[0])
            assert check['uuid']==epoch and check['roundtrip'] and not check['console']
            assert check['files']==device['files']
    assert (job/'returned.json').exists(),f'Not collected: {job.name}'
    ret=read(job/'returned.json')
    assert ret['source']==launch['remote'] and ret['archive']==sha(job/'return.tar')
    assert all(sha(job/p)==s for p,s in ret['files'].items())
    if ret['exit']==0:
        proof=job/'verified.json'
        assert proof.is_file()
    else:
        proof=job/'closed_failure.json'
        issue=read(proof)
        assert issue['failed'] and issue['returned']==sha(job/'returned.json')
        retry=R/issue['replacement']
        assert retry.parent==R and read(retry/'returned.json')['exit']==0
        assert sha(retry/'verified.json')==issue['verified']
    return dict(verification=sha(proof),archive=ret['archive'],exit=ret['exit'],bind=sha(binder),uuid=epoch)


def files():
    resume.evidence()
    results={f.parent.name:one(f.parent) for f in sorted(R.glob('*/launched.json'))}
    assert set(resume.PRIOR)<=set(results)
    # The packet left with only a queued line on the old device has its own interruption evidence.
    # The replacement run must be collected. Never invent a successful prior exit for an aborted queue.
    assert results['focus_smoke02']['exit']==0 and results['focus_fit02']['exit']==0
    return results


def complete():
    runs=files()
    for kind in ('math','state','trim','recall','relation','depth'):
        assert any(k.startswith(kind+'_fit') and v['exit']==0 for k,v in runs.items()),kind
    choices=[p for p in R.glob('focuscheck*/stats.json') if read(p)['run'][1]=='focus_fit02']
    assert len(choices)==1
    arm=read(choices[0])['decision']['train']
    if arm:
        assert any(k.startswith(arm+'_fit') and v['exit']==0 for k,v in runs.items())
    if (R/'canprep01/locked.json').exists():
        from .modal import NAMES
        for name in NAMES:
            assert runs[name]['exit']==0
            first=read(R/name/'equal_prefix.json')
            assert first['anchors']==12 and first['verified']==runs[name]['verification'] and first['torch_equal']
    return runs


def main(mode,tag):
    hidden()
    assert mode in ('files','check','remind')
    with resume.rebound(),patch.object(idle,'files',complete if mode=='remind' else files):
        idle.main(mode,tag)


if __name__=='__main__':
    assert __debug__
    main(*sys.argv[1:])
