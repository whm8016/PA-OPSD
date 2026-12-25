from . import *
import ctypes,sys,subprocess,shutil,re,math,datetime
from ..study_cards.math_teacher.ship import launch as queued
from ..dk_teacher128.remote import connect,parent
from ..opd_evolution_research.adaptive.bridge import frozen

def now():
    return datetime.datetime.now().astimezone().isoformat()

def session():
    hidden()
    plan=read(R/'plan.json')
    identity=G/'identity06_21592.json'
    assert plan['identity']==sha(identity) and read(identity)['uuid']==UUID and read(identity)['port']==PORT
    return connect(R,PORT,UUID)

def check(tag):
    d=R/tag
    d.mkdir()
    if not (R/'plan.json').exists():
        dump(R/'plan.json',dict(identity=sha(G/'identity06_21592.json'),base=BASE,arm=['blend','local'],parent=sha(A/'plan.json'),fixed=sha(PANEL),api=0,sealed=False,seed=42,at=now()))
    ctl=session()
    s=ctl.ship
    info=s.ssh(s.identity()+'date -Is; nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv')
    assert UUID in info and not ctypes.windll.kernel32.GetConsoleWindow()
    dump(d/'verified.json',dict(time=now(),port=PORT,uuid=UUID,plan=sha(R/'plan.json'),hidden=True,echo=sha(R/'echo0.json'),info=info,queue=ctl.queue(),base=frozen()['base']))
    print(info,read(d/'verified.json')['queue'])
if __name__=='__main__' and sys.argv[1]=='check':
    check(sys.argv[2])
def panel():
    source=A/'first_fit01/payload'
    demo=A/'demo_fit01/payload'
    prev=B/'probe_fit01/payload'
    for p in (source,demo,prev):
        b=read(p/'bind.json')
        assert all(sha(p/k)==v for k,v in b['sha'].items())
    plan=read(A/'plan.json')
    assert plan['base']==BASE and plan['fit']==read(PANEL)['fit']
    assert sha(source/'dev.jsonl')==sha(demo/'dev.jsonl')
    assert [x['id'] for x in rows(source/'dev.jsonl')]==plan['dev'] and len(plan['dev'])==140
    table=[]
    for i,(d,f,b,a) in enumerate(zip(rows(demo/'fit.jsonl'),rows(source/'fit.jsonl'),rows(prev/'probe.jsonl'),rows(X/'audit01/read.jsonl'),strict=True)):
        assert d['id']==f['id']==b['id']==a['id']==plan['fit'][i]
        assert d['public']==f['public']==b['public'] and d['prediction']==f['prediction']
        x=dict(i=i,id=d['id'],public=d['public'],demo=d['gold'],active=bool(b['accepted']))
        assert all(d['keep']) and x['active']==(0 in f['keep'])
        if x['active']:
            k=f['keep'].index(1)
            end=k+sum(f['keep'])
            assert f['keep']==[0]*k+[1]*(end-k)+[0]*(len(f['keep'])-end)
            assert b['old'][:k]==f['gold'][:k] and a['v']['bound'] and b['reason']
            action=next(e for e in b['eligible'] if e['name']=='action')
            assert (b['old'][:action['k']]+action['a'])==f['gold'][:end]
            msg=[dict(z) for z in x['public']]
            msg[-1]['content']+='\n仅供教师备课，勿转述批注。请依据当前题和可见历史，保留正确数学关系，不揣测儿童经历，不写题号。\n核实依据：'+b['reason']+'\n可参考的一个教学动作：'+a['v']['first']
            x.update(k=k,fix=f['gold'][:end],teacher=msg,kind=b['kind'],old=b['old'],action=action,step=a['v']['first'])
        else:
            assert f['gold']==d['gold'] and all(f['keep'])
        table.append(x)
    assert len(table)==128 and sum(x['active'] for x in table)==36
    return table

def prepare(tag):
    d=R/tag
    d.mkdir()
    x=panel()
    lines(d/'data.jsonl',x)
    print('rows',len(x),'active',[(r['i'],r['k']) for r in x if r['active']])
    dump(d/'verified.json',dict(input=sha(d/'data.jsonl'),plan=sha(R/'plan.json'),dev=140,fit=128,n=36,counts=[sum(len(r['demo']) for r in x),sum(len(r['fix'])-r['k'] for r in x if r['active'])]))
if __name__=='__main__' and sys.argv[1]=='prepare':
    prepare(sys.argv[2])
def packet(job,key,sm):
    p=job/'payload'
    p.mkdir(parents=True)
    first=A/'first_fit01/payload'
    data=panel()
    assert data==rows(R/'data01/data.jsonl') and read(R/'data01/verified.json')['input']==sha(R/'data01/data.jsonl')
    indices=[0,4,44,124] if sm else list(range(128))
    lines(p/'fit.jsonl',[data[i] for i in indices] if key=='probe' else data)
    shutil.copyfile(first/'code.zip',p/'code.zip')
    if key=='probe':
        shutil.copyfile(B/'probe_fit01/payload/boot.py',p/'boot.py')
        shutil.copyfile(S/'probe.py',p/'gpu.py')
    else:
        for name in ['original.py','dev.jsonl','gpu.py']:
            shutil.copyfile(first/name,p/name)
        shutil.copyfile(S/'learn.py',p/'learn.py')
    for f in p.glob('*.py'):
        compile(f.read_text('utf8'),f.name,'exec')
    cfg=dict(key=key,smoke=sm,smoke_indices=indices,arm='joint',uuid=UUID,parent=BASE,plan=sha(R/'plan.json'),input=sha(R/'data01/data.jsonl'),sha={f.name:sha(f) for f in p.iterdir()})
    dump(p/'bind.json',cfg)
    return cfg

def validate(job):
    p=job/'payload'
    b=read(p/'bind.json')
    assert b['plan']==sha(R/'plan.json') and b['input']==sha(R/'data01/data.jsonl') and b['uuid']==UUID
    assert all(sha(p/k)==v for k,v in b['sha'].items())
    ret=read(job/'returned.json')
    assert ret['exit']==0 and ret['archive']==sha(job/'return.tar') and all(sha(job/k)==v for k,v in ret['files'].items())
    v=job/'result'
    done=read(v/'done.json')
    data=panel()
    samples=[data[i] for i in b['smoke_indices']]
    assert done['teacher']==BASE and len(samples)==(4 if b['smoke'] else 128)
    info=dict(key=b['key'],n=len(samples),steps=done['steps'],api=0,returned=sha(job/'returned.json'),bind=sha(p/'bind.json'))
    if b['key']=='probe':
        pr=rows(v/'probe.jsonl')
        expected=rows(A/'first_fit01/result/rollouts.jsonl')
        assert done['steps']==0 and len(pr)==len(samples)
        for x,y in zip(pr,samples,strict=True):
            assert x['id']==y['id'] and x['prompt']==expected[y['i']]['prompt'] and x['active']==y['active']
            if x['active']:
                assert x['pre']==y['old'][:y['action']['k']] and x['t']!=x['prompt']
                assert len(x['hint']['new'])==len(y['action']['a']) and len(x['hint']['old'])==len(y['action']['b'])
        use=[x for x in pr if x['active']]
        for k,ls in [('all',use),('math',[x for x in use if x['kind']=='math'])]:
            assert ls
            gap=[x['hint']['gap']-x['public']['gap'] for x in ls]
            info[k]=dict(n=len(ls),step_up=sum(z>0 for z in gap),mean_delta=sum(gap)/len(ls),new_first_favored=sum(x['hint']['margin']>0 for x in ls),up_first=sum(x['hint']['margin']>x['public']['margin'] for x in ls),toward=sum(x['direction']>0 for x in ls))
    else:
        from .verify import verify
        info.update(verify(job,b,samples))
    if not (job/'verified.json').exists():dump(job/'verified.json',info)
    assert read(job/'verified.json')==info
    print('verified',job.name,info,flush=True)
    return info

def execute(*names):
    ctl=session()
    s=ctl.ship
    assert read(R/'access01/verified.json')['echo']==sha(R/'plan.json')
    assert s.WHERE=='opsd-bupt/runs/adaptive_'+R.name
    for name in names:
        key,phase,num=re.fullmatch('(probe|blend|local)_(smoke|fit)([0-9]{2})',name).groups()
        sm=phase=='smoke'
        if key=='local':
            gate=read(R/'probe_fit01/verified.json')
            assert gate['all']['n']==36 and gate['all']['mean_delta']>0 and gate['all']['step_up']>18
        job=R/name
        if not job.exists():packet(job,key,sm)
        p=job/'payload'
        cfg=read(p/'bind.json')
        assert cfg['key']==key and cfg['smoke']==sm and cfg['plan']==sha(R/'plan.json')
        assert all(sha(p/k)==v for k,v in cfg['sha'].items())
        if not sm:
            pilot=R/(key+'_smoke'+num)
            assert read(pilot/'verified.json')['n']==4
            prior=read(pilot/'payload/bind.json')
            assert sha(pilot/'payload/bind.json')==read(pilot/'verified.json')['bind']
            assert all(v==prior['sha'][k] for k,v in cfg['sha'].items() if k!='fit.jsonl' or key!='probe')
        cmd=f'env OPSD_EXPECTED_CARD={UUID} {s.PY} -B -u gpu.py {s.MODEL} {parent}'
        dest=s.WHERE+'/'+name
        if not (job/'launched.json').exists():
            alive=s.ssh(s.identity()+f'test ! -e {dest}; date -Is; nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader')
            assert UUID in alive and not (job/'send.tgz').exists()
            dump(job/'device.json',dict(uuid=UUID,queue=ctl.queue(),live=alive,at=now(),bind=sha(p/'bind.json')))
            assert queued(job,p,cmd,5400,wait_card=UUID)==dest
        sent=read(job/'launched.json')
        assert sent['sha']==sha(job/'send.tgz') and sent['command']==cmd and sent['remote']==dest
        assert read(job/'device.json')['bind']==sha(p/'bind.json')
        print(now(),name,flush=True)
        if not (job/'returned.json').exists():s.collect(job,dest,20100)
        validate(job)
    print('queue',ctl.queue())
if __name__=='__main__' and sys.argv[1]=='run':
    execute(*sys.argv[2:])
if __name__=='__main__' and sys.argv[1]=='other':
    from ..skill_evolution.transfer import call,opts,host
    hidden()
    port=21647
    prior=read(B/'connect05/21647.json')
    src=B/'access01/access.json'
    assert sha(src)==prior['ref'] and read(src)['host']==host and read(src)['port']==port
    job=R/sys.argv[2]
    job.mkdir()
    try:
        status=call('ssh',*opts,'-o','HostKeyAlias=[gpu.example.invalid]:21592','-p',str(port),host,'nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv')
    except Exception as e:
        status=str(e)
    dump(job/'status.json',dict(port=port,time=now(),previous=prior['ref'],status=status))
    print(status)

def finish(tag):
    from ..tutor_loss20 import idle as notice
    import time
    folder=R/tag
    folder.mkdir()
    archive={}
    for a in R.glob('*/launched.json'):
        j=a.parent
        assert read(a)['sha']==sha(j/'send.tgz')
        assert read(a)['remote'].endswith('/'+R.name+'/'+j.name) or read(a)['remote'].endswith('/adaptive_'+R.name+'/'+j.name)
        ret=read(j/'returned.json')
        assert ret['archive']==sha(j/'return.tar') and all(sha(j/k)==v for k,v in ret['files'].items())
        assert read(j/'verified.json')['returned']==sha(j/'returned.json')
        archive[j.name]=sha(j/'verified.json')
    assert any(k.startswith('blend_fit') for k in archive) and any(k.startswith('local_fit') for k in archive)
    ctl=session()
    def snapshot():
        s=ctl.ship
        info=s.ssh(s.identity()+'nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits').strip()
        device,mem,load=map(str.strip,info.split(','))
        assert device==UUID
        queue=ctl.queue()
        return dict(at=now(),gpu=info,queue=queue,idle=not queue and int(mem)<800 and int(load)==0)
    a=snapshot()
    time.sleep(6)
    b=snapshot()
    idle=a['idle'] and b['idle']
    dump(folder/'verified.json',dict(at=now(),port=PORT,uuid=UUID,files=archive,checks=[a,b],idle=idle,released=False))
    print(a,b,flush=True)
    if idle:
        notice.PORT=PORT
        notice.notify(folder)
if __name__=='__main__' and sys.argv[1]=='finish':
    finish(sys.argv[2])
