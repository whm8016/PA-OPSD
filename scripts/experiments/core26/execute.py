"""Same device guard as main24, immutable payloads, fail closed between runs."""
import shutil,re,sys,json
from . import *
from .plan import DATA,AUD,SPECS,SMOKE,verify as plan
from .remote import queued,status,parent

DET=OLDDEV.parent/'deterministic.py'
def files(arm):
    m={'gpu.py':S/'gpu.py','deterministic.py':DET,'code.zip':PRE/'code.zip'}
    assert sha(DET)=='a866c0d133aa6b34cfdef1c21ce1dbfa6af349a527b8e61fd22c4cfb970a6fa9'
    if arm=='p0':m['device_probe.py']=S/'device_probe.py'
    elif arm not in ('raw','b0'):
        m['learn.py']=S/'learn.py'
        m['prior.py']=S.parent/'main24/learn.py'
        assert sha(m['prior.py'])=='3ade31385a2f56431158461865afc4c2e0101870ff76d8be6f14ba116f47b3b9'
    return m

def cohort(arm,short):
    names=['p0'] if arm=='p0' else ['dev'] if arm in ('b0','raw') else ['fit','dev']
    out={}
    for name in names:
        xs=rows(DATA/(name+'.jsonl'))
        assert [x['id'] for x in xs]==read(R/'plan.json')['definition']['dev' if name=='dev' else 'fit']
        if short:xs=xs[:4] if name=='dev' else [xs[i] for i in SMOKE]
        out[name]=xs
    return out
def sources(arm):return {n:sha(f) for n,f in files(arm).items()}
def config(arm,short,p):
    a=plan()
    return dict(arm=arm,short=short,spec=a['arms'].get(arm),budget=a['dev_budget'],parent=BASE,
                uuid=GPU,plan=sha(R/'plan.json'),sha={f.name:sha(f) for f in p.iterdir() if f.name not in {'bind.json','launch.sh'}})
def stage(job,arm,short):
    p=job/'payload';p.mkdir(parents=True)
    for n,f in files(arm).items():
        shutil.copyfile(f,p/n)
        if n.endswith('.py'):compile(f.read_text('utf8'),n,'exec')
    for name,xs in cohort(arm,short).items():lines(p/(name+'.jsonl'),xs)
    dump(p/'bind.json',config(arm,short,p))

def validate(job,arm,short):
    p=job/'payload';cfg=read(p/'bind.json')
    assert cfg==config(arm,short,p)
    assert all(cfg['sha'][k]==h for k,h in sources(arm).items())
    assert all(rows(p/(n+'.jsonl'))==xs for n,xs in cohort(arm,short).items())
    return cfg

def attest(job):
    if (job/'reuse.json').exists():
        from .baselines import validate as baseline
        a=baseline(job)
        assert read(job/'verified.json')==a
        return a
    from .checks import check
    c=read(job/'payload/bind.json')
    validate(job,c['arm'],c['short'])
    assert read(job/'returned.json')['exit']==0
    answer=check(job,c)
    if not (job/'verified.json').exists():dump(job/'verified.json',answer)
    saved=read(job/'verified.json')
    if 'sha' in answer and 'sha' not in saved:
        assert c['arm'] in ('b0','raw') and saved['artifacts']['responses.jsonl']==answer['sha']
        answer.pop('sha')
    assert answer==saved
    return answer
def gates(arm,short):
    if not short:
        for receipt in sorted(R.glob(arm+'_short??/verified.json'),reverse=True):
            a=read(receipt)
            if a['sources']==sources(arm) and a['plan']==sha(R/'plan.json') and a['arm']==arm and a['short']:
                assert attest(receipt.parent)==a
                return
        raise RuntimeError('Missing matching one-batch receipt '+arm)

def send(ctl,name):
    arm,phase,r=re.fullmatch(r'(p0|raw|b[0-6])_(short|full)([0-9]{2})',name).groups()
    short=phase=='short';job=R/name;p=job/'payload'
    if (job/'verified.json').exists():
        print('verified reuse',name,attest(job)['n'],flush=True);return
    if arm in ('b5','b6'):
        from .probe import gate
        assert gate()
    gates(arm,short)
    s=ctl.ship;dest=s.WHERE+'/'+name;limit=5400
    command=f'env OPSD_EXPECTED_CARD={GPU} {s.PY} -B -u gpu.py {s.MODEL} {parent}'
    if not (job/'launched.json').exists():
        assert not job.exists()
        stage(job,arm,short)
        validate(job,arm,short)
        online=status(ctl)
        s.ssh(s.identity()+f'test ! -e {dest}')
        dump(job/'device.json',dict(**online,bind=sha(p/'bind.json'),uuid=GPU))
        assert queued(job,p,command,limit,wait_card=GPU)==dest
    launch=read(job/'launched.json')
    assert launch['command']==command and launch['remote']==dest and launch['sha']==sha(job/'send.tgz')
    assert read(job/'device.json')['bind']==sha(p/'bind.json')
    script=(p/'launch.sh').read_text('utf8')
    assert script.count('flock ')==3 and 'AUTO_POWEROFF=0' in script and 'shutdown' not in script
    assert script.count('.math_teacher_1218_'+GPU+'.lock')==1 and script.count('experiment-'+GPU+'.lock')==1
    print(name,'submitted',flush=True)
    if not (job/'returned.json').exists():s.collect(job,dest,limit+14900)
    a=attest(job)
    print(name,'verified',a['n'],a['steps'],a['seconds'],flush=True)
def verify_short():
    # Check all eight short receipts together, including the actual on-policy tokens.
    from .review import audit
    d=R/'short_check01'
    jobs=[arm+'_short01' for arm in SPECS]
    assert all((R/v/'verified.json').is_file() for v in jobs)
    if not d.exists():audit(d.name,*jobs)
    v=read(d/'verified.json')
    assert v['plan']==sha(R/'plan.json') and v['mode']=='short' and v['active']==3
    assert v['matched']==4 and v['pre_step1_same'] and set(v['runs'])==set(SPECS)
    assert all(sha(R/t/'verified.json')==v['artifacts'][k] for k,t in v['runs'].items())
    assert v['code']==sha(S/'review.py')

def main(ctl,op,names):
    assert op=='run'
    if any(re.fullmatch(r'b[1-6]_full[0-9]{2}',n) for n in names):verify_short()
    for name in names:send(ctl,name)
