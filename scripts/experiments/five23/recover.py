"""Restore the interrupted local_fit01. No optimization, remote logs stay immutable."""
from . import *
from ..skill_evolution import transfer as io
import sys,os,subprocess,datetime,time,tarfile,shutil,json

OLD=R/'local_fit01'
P=OLD/'payload'
D=R/'recover01'
REMOTE='opsd-bupt/runs/adaptive_'+R.name
CARD='GPU-4ed11dec-763a-5290-a599-35ee2e0e4faf'
ADAPTER='e5fa5468bbefdf50fa338fe4a162b2f6675fb03adb05f46f1061ab4471ff37e5'
def now():
    return datetime.datetime.now().astimezone().isoformat()

def check_partial():
    assert sha(D/'saved.tar')=='602a49919c5b4c9e423cd00023ee16e4e5cc12dfb62a3e794ad3cf9688aeef14'
    import hashlib
    with tarfile.open(D/'saved.tar') as arc:
        for m in arc:
            if m.isfile(): assert sha(D/m.name)==hashlib.sha256(arc.extractfile(m).read()).hexdigest()
    assert sha(D/'bind.json')==sha(P/'bind.json')==read(OLD/'device.json')['bind']
    assert sha(D/'result/adapter/adapter_model.safetensors')==ADAPTER
    b=read(P/'bind.json')
    assert b['key']=='local' and not b['smoke'] and b['uuid']==UUID and b['parent']==BASE
    assert b['plan']==sha(R/'plan.json') and b['input']==sha(R/'data01/data.jsonl')
    assert all(sha(P/k)==v for k,v in b['sha'].items())
    assert len(rows(D/'result/steps.jsonl'))==32 and len(rows(D/'result/rollouts.jsonl'))==128
    old=rows(D/'result/responses.jsonl')
    assert len(old)==72 and [x['id'] for x in old]==[x['id'] for x in rows(P/'dev.jsonl')[:72]]
    return old

TAIL="""
from peft import set_peft_model_state_dict
torch.use_deterministic_algorithms(True)
src=Path('../local_fit01/result/adapter')
assert hashlib.sha256((src/'adapter_model.safetensors').read_bytes()).hexdigest()==WEIGHT
set_peft_model_state_dict(net,warm.weights(src),adapter_name='default')
norms=warm.audit(net,parent,initial=False)
net.eval()
net.load_adapter(src,adapter_name='test')
net.set_adapter('test')
net.requires_grad_(False)
net.eval()
assert all(not p.requires_grad for p in net.parameters())
assert all(torch.equal(p,dict(net.named_parameters())[n.replace('.test.', '.default.')]) for n,p in net.named_parameters() if '.test.' in n)
dev=read('dev')
assert len(dev)==140
prior=read('../local_fit01/result/responses')
assert len(prior)==72
gen(dev[60:72],'replay')
assert read('result/replay')==prior[60:72], 'replay differs'
print('REPLAY_VERIFIED',flush=True)
gen(dev[72:],'tail')
assert len(read('result/tail'))==68
assert not any(p.grad is not None for p in net.parameters())
(out/'restored.json').write_text(json.dumps(dict(norms=norms,rows=68,replay=12,seed=42,teacher=warm.validate(parent),adapter=WEIGHT,updates=0,torch=torch.__version__,peak=torch.cuda.max_memory_allocated(),seconds=time.time()-start,gpu=torch.cuda.get_device_name()),allow_nan=False))
"""
def program():
    prefix=(P/'gpu.py').read_text('utf8').split('arm = cfg["arm"]')[0]
    assert 'def gen(' in prefix and 'learn.train' not in prefix
    return prefix+'\nWEIGHT='+repr(ADAPTER)+'\n'+TAIL

def wire(kind,*args):
    opts=io.opts+['-o','HostKeyAlias=[gpu.example.invalid]:21592']
    if kind=='ssh':return io.call('ssh',*opts,'-p','21647',io.host,*args)
    return io.call('scp',*opts,'-q','-P','21647',*args)

def go(tag):
    hidden()
    check_partial()
    assert read(O/'main24_20261221_r1/rejoin01/21647.json')['uuid']==CARD
    d=R/tag
    d.mkdir()
    path=REMOTE+'/'+tag
    ident='set -eu; test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = '+CARD+'; '
    stamp=wire('ssh',ident+'date -Is; nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader; cd '+REMOTE+'/local_fit01; sha256sum send.tgz bind.json result/adapter/adapter_model.safetensors result/responses.jsonl')
    assert [s.split()[0] for s in stamp.splitlines()[-4:]]==[sha(OLD/'send.tgz'),sha(P/'bind.json'),ADAPTER,sha(D/'result/responses.jsonl')]
    probe=d/'probe.txt'
    probe.write_text(tag+' '+now())
    wire('ssh',ident+'mkdir '+path)
    wire('scp',str(probe),io.host+':'+path+'/probe.txt')
    wire('scp',io.host+':'+path+'/probe.txt',str(d/'echo.txt'))
    assert sha(probe)==sha(d/'echo.txt')
    dump(d/'device.json',dict(time=now(),route=stamp,hidden=True,flags=subprocess.CREATE_NO_WINDOW,probe=sha(probe),port=21647,uuid=CARD))
    (d/'resume.py').write_text(program(),encoding='utf8',newline='\n')
    cmd=read(OLD/'launched.json')['command'].replace(UUID,CARD).replace(' gpu.py ',' resume.py ')
    assert ' resume.py ' in cmd
    launch=(P/'launch.sh').read_text().split('exec 9>')[0].replace(UUID,CARD)
    launch+='''test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || { echo 98 >exitcode; exit 98; }
rc=0
timeout -k 20s 1200s '''+cmd+''' || rc=$?
echo "$rc" >exitcode
'''
    (d/'resume.sh').write_text(launch,encoding='utf8',newline='\n')
    for k in ('resume.py','resume.sh'):
        wire('scp',str(d/k),io.host+':'+path+'/'+k)
    checks='; '.join('echo "'+sha(d/k)+'  '+k+'" | sha256sum -c -' for k in ('resume.py','resume.sh'))
    src='tar -xzf ../local_fit01/send.tgz'
    ticket=wire('ssh',ident+'cd '+path+'; '+checks+'; '+src+'; (nohup bash resume.sh </dev/null >resume.log 2>&1 & echo $! >pid); cat pid')
    dump(d/'launched.json',dict(time=now(),cmd=cmd,receipt=ticket,source=sha(D/'saved.tar'),script=sha(d/'resume.py'),shell=sha(d/'resume.sh'),remote=path))
    collect(tag)

def collect(tag):
    hidden()
    d=R/tag
    path=REMOTE+'/'+tag
    assert read(d/'launched.json')['remote']==path
    for _ in range(1250):
        try:
            s=wire('ssh','set -eu; cd '+path+'; tail -4 resume.log; if test -f exitcode; then echo rc=$(cat exitcode); fi')
        except Exception as e:s=str(e)
        with (d/'polls.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(at=now(),reply=s))+'\n')
        if s.strip().endswith('rc=0'):break
        if '\nrc=' in s:raise RuntimeError(s)
        time.sleep(12)
    else:raise TimeoutError
    files=['result/tail.jsonl','result/replay.jsonl','result/restored.json','resume.log','exitcode']
    sums=wire('ssh','set -eu; cd '+path+'; sha256sum '+' '.join(files)).splitlines()
    got=d/'returned';got.mkdir()
    for name,line in zip(files,sums,strict=True):
        item=got/Path(name).name
        wire('scp',io.host+':'+path+'/'+name,str(item))
        assert line.split()==[sha(item),name]
    dump(d/'receipt.json',dict(at=now(),sums=sums,api=0,updates=0))
    print('verified transport',tag)

def merge(tag):
    from .run import panel
    from .verify import verify
    from safetensors import safe_open
    from collections import Counter
    d=R/tag
    raw=d/'returned'
    old=check_partial()
    assert read(d/'launched.json')['script']==sha(d/'resume.py')
    assert (d/'resume.py').read_text('utf8')==program()
    for line in read(d/'receipt.json')['sums']:
        h,k=line.split()
        assert sha(raw/Path(k).name)==h
    assert (raw/'exitcode').read_text().strip()=='0'
    assert rows(raw/'replay.jsonl')==old[60:72]
    extra=rows(raw/'tail.jsonl')
    assert len(extra)==68
    expected=rows(P/'dev.jsonl')
    assert [x['id'] for x in old+extra]==[x['id'] for x in expected]
    assert len({x['id'] for x in expected})==140
    assert sha(P/'dev.jsonl')==sha(R/'blend_fit01/payload/dev.jsonl')
    assert sha(P/'fit.jsonl')==sha(R/'blend_fit01/payload/fit.jsonl')
    xs=panel()
    assert xs==rows(P/'fit.jsonl')==rows(R/'data01/data.jsonl')
    for k in ('code.zip','gpu.py','original.py','learn.py'):
        assert sha(P/k)==sha(R/'blend_fit01/payload'/k)
    v=d/'result'
    if not v.exists():
        shutil.copytree(D/'result',v,ignore=shutil.ignore_patterns('responses.jsonl'))
        (v/'responses.jsonl').write_bytes((D/'result/responses.jsonl').read_bytes()+(raw/'tail.jsonl').read_bytes())
    for f in (D/'result').rglob('*'):
        if f.is_file() and f.name!='responses.jsonl': assert sha(f)==sha(v/f.relative_to(D/'result'))
    assert rows(v/'responses.jsonl')==old+extra
    restored=read(raw/'restored.json')
    restored['steps']=len(rows(v/'steps.jsonl'))
    with safe_open(v/'adapter/adapter_model.safetensors',framework='np') as f:
        restored['params']=len(f.keys())
    detail=verify(d,read(P/'bind.json'),xs,recovered=restored)
    log=rows(v/'rollouts.jsonl')
    assert sha(v/'adapter/adapter_model.safetensors')==ADAPTER
    group=Counter((x['kind'],int('kl' in z)) for x,z in zip(xs,log,strict=True) if x['active'])
    audit={k:dict(eligible=group[k,0]+group[k,1],used=group[k,1]) for k,_ in group}
    ids=[(x['i']+1,x['k'],y['h'],len(y['live']),next((i for i,(s,t) in enumerate(zip(x['fix'][:x['k']],y['live'])) if s!=t),None)) for x,y in zip(xs,log) if x['active'] and 'kl' not in y]
    receipt=dict(key='local',n=128,steps=32,api=0,bind=sha(P/'bind.json'),partial=sha(D/'saved.tar'),
                 training_gpu=UUID,original_exit=None,original_done=False,restoration=tag,regeneration_gpu=CARD,
                 zero_update_receipt=sha(d/'receipt.json'),rows_prior=72,rows_replayed=12,rows_added=68,
                 categories=audit,missed_id_k_h_length_first_diff=[list(item) for item in ids],**detail)
    if not (d/'verified.json').exists():dump(d/'verified.json',receipt)
    assert read(d/'verified.json')==receipt
    if not (OLD/'result').exists():shutil.copytree(v,OLD/'result')
    assert all(sha(OLD/'result'/f.relative_to(v))==sha(f) for f in v.rglob('*') if f.is_file())
    if not (OLD/'verified.json').exists():dump(OLD/'verified.json',receipt)
    assert receipt==read(OLD/'verified.json')
    print(receipt)

if __name__=='__main__':
    import re
    tag=sys.argv[-1]
    assert re.fullmatch('regen[0-9]{2}',tag)
    if sys.argv[1]=='start':
        with (R/(tag+'.log')).open('xb') as log:
            p=subprocess.Popen([sys.executable,'-B','-u','-X','utf8','-m',__package__+'.recover','go',tag],env={**os.environ,'PYTHONHASHSEED':'0'},creationflags=subprocess.CREATE_NO_WINDOW,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        print(p.pid)
    elif sys.argv[1]=='go':go(tag)
    elif sys.argv[1]=='collect':collect(tag)
    elif sys.argv[1]=='merge':merge(tag)
