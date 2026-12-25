"""Import only unchanged raw and frozen SFT420 readouts, with original proof."""
from . import R,rows,sha,read,dump,BASE
from .plan import verify,DATA
from .repair import FIRST,NEW
import shutil

def validate(job):
    from .checks import check
    from .execute import cohort,sources
    assert R.name==NEW and job.parent==R
    p=verify()
    b=read(job/'reuse.json')
    src=FIRST/job.name
    v=read(src/'verified.json')
    arm=v['arm'];short=v['short']
    assert arm in ('raw','b0') and job.name==arm+('_short01' if short else '_full01')
    assert v['plan']==b['plan']==sha(FIRST/'plan.json')==p['prior'] and b['source']==sha(src/'verified.json')
    ref=read(FIRST/('short_check01' if short else 'full_check01')/'verified.json')
    assert ref['artifacts'][arm]==b['source'] and ref['runs'][arm]==job.name
    old=read(src/'payload/bind.json')
    assert old['parent']==BASE and old['budget']==p['dev_budget'] and old['plan']==p['prior'] and old['spec']==p['arms'][arm]
    assert old['arm']==arm and old['short']==short and old['uuid']==p['device']
    assert sha(src/'payload/bind.json')==b['bind'] and read(src/'returned.json')['exit']==0
    assert sources(arm)==v['sources'] and all(old['sha'][k]==q for k,q in sources(arm).items())
    assert all(sha(src/'payload'/k)==val for k,val in old['sha'].items())
    assert sha(job/'payload/dev.jsonl')==old['sha']['dev.jsonl'] and rows(job/'payload/dev.jsonl')==cohort(arm,short)['dev']
    assert all(sha(job/'result'/file)==sha(src/'result'/file)==digest for file,digest in v['artifacts'].items())
    assert v['init']==v['final'] and not v['steps'] and v['api']==0
    # A new protocol receipt explicitly links the measured job, keeping its archived plan intact.
    measured=check(job,old)
    assert {**v,'sha':v['artifacts']['responses.jsonl']}==measured
    return dict(measured,plan=sha(R/'plan.json'),reused=True,original_plan=p['prior'],receipt=b['source'],
                origin=job.name,proof=sha(job/'reuse.json'),new_gpu_seconds=0)
def reuse():
    assert R.name==NEW
    plan=verify()
    assert sha(FIRST/'data02/dev.jsonl')==sha(DATA/'dev.jsonl')
    for arm in ('raw','b0'):
        for phase in ('short','full'):
            name=arm+'_'+phase+'01'
            src=FIRST/name;target=R/name
            if not (target/'reuse.json').exists():
                (target/'payload').mkdir(parents=True)
                shutil.copyfile(src/'payload/dev.jsonl',target/'payload/dev.jsonl')
                shutil.copytree(src/'result',target/'result')
                dump(target/'reuse.json',dict(source=sha(src/'verified.json'),plan=plan['prior'],bind=sha(src/'payload/bind.json'),
                    original=src.as_posix(),basis='identical current input tokens, snapshot, script, model state, inference settings and response hashes'))
            v=validate(target)
            if not (target/'verified.json').exists():dump(target/'verified.json',v)
            assert v==read(target/'verified.json')
            print(name,'reused',v['n'],v['sha'])
