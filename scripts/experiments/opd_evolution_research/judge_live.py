"""One-use, auditable LongTutor Content-only transport. Never called by the GPU/CPU launcher."""
import ctypes,datetime,os,sys,subprocess as sp,time,re,shutil,tempfile
from unittest.mock import patch
from types import SimpleNamespace as NS
from .common import *
from . import budget as b
from . import content_deck as deck
LEDGER=ROOT/'third_content_42_J'
def stamp():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def durable(path,x,mode='a'):
    with path.open(mode,encoding='utf8',newline='\n') as f:
        print(json.dumps(x,ensure_ascii=False),file=f,flush=True)
        os.fsync(f.fileno())
def preflight(out,frozen):
    a=read(use(frozen,'authorization.json'))
    assert a['cap']==b.CAP==168 and a['retries']==0 and a['people']==28 and a['models']==list(b.MODELS)
    assert a['plan']==b.PLAN_HASH and a['prior']==b.PRIOR and a['condition']=='J' and a['seed']==42
    assert a['gateway']==deck.GATEWAY and a['model']==deck.MODEL and a['provider']==b.PROVIDER
    assert all(sha(DIR/f)==sha(out/'code'/f)==sha(ROOT/frozen/'code'/f)==h for f,h in a['code'].items())
    sc,links,tasks=b.materialize()
    assert tasks==rows(use(frozen,'jobs.jsonl')) and links==rows(use(frozen,'samples.jsonl'))
    assert len(tasks)==a['planned']<=168 and len(set(t['request'] for t in tasks))==len(tasks)
    assert a['jobs']==sha(use(frozen,'jobs.jsonl')) and a['links']==sha(use(frozen,'samples.jsonl'))
    lines(out/'samples.jsonl',links);write(out/'authorization.json',a)
    assert sha(out/'samples.jsonl')==a['links']
    return sc,a,tasks

def invoke(out,frozen):
    assert os.name=='nt' and not ctypes.windll.kernel32.GetConsoleWindow()
    assert out.parent==ROOT and re.fullmatch('third_grade[0-9]{2}',out.name)
    assert os.environ.get('PYTHONHASHSEED')=='0' and sys.flags.optimize==0
    sc,a,tasks=preflight(out,frozen)
    g=b.verify_provider()
    curl=Path(os.environ['SystemRoot'])/'System32/curl.exe'
    assert curl.is_file()
    original=sp.run
    def hidden(*args,**kw):return original(*args,**kw,creationflags=sp.CREATE_NO_WINDOW)
    # Campus resolver on the authorized BUPT host returned vn.bupt.edu.cn (gateway.example.invalid).
    # Pin the address only for this process. Keep the original TLS host, verification and request URL.
    addr='myai.bupt.edu.cn:443:gateway.example.invalid'
    probe=hidden([str(curl),'-q','-sS','--retry','0','--resolve',addr,'--max-time','8','--head',
             'https://myai.bupt.edu.cn/','-o','NUL','-w','%{http_code} %{ssl_verify_result} %{remote_ip}'],
            capture_output=True,check=False,timeout=10)
    assert not probe.returncode and probe.stdout==b'200 0 gateway.example.invalid'
    write(out/'transport.json',dict(host='myai.bupt.edu.cn',campus=addr,verified=probe.stdout.decode(),
          auth_probe=False,ssl_verification=True,prior='third_grade01',retry_slots=False))
    with patch.object(sp,'run',hidden):
        token=g.key()
    if not token or any(c in token for c in '"\r\n\\'):raise RuntimeError('provider credential unavailable')
    # No other branch's permission or ledger is read. A shared claim per request excludes retransmission.
    LEDGER.mkdir(exist_ok=True)
    bind=dict(plan=a['plan'],prior=a['prior'],jobs=a['jobs'],links=a['links'],cap=b.CAP,limit=len(tasks),
              requests=[j['request'] for j in tasks],retries=0,scope='opd_evolution_research, third branch only')
    if not (LEDGER/'match.json').exists():durable(LEDGER/'match.json',bind,'x')
    assert read(LEDGER/'match.json')==bind
    tdir=Path('.codex_tmp/opd_evolution_research/semantic')
    tdir.mkdir(parents=True,exist_ok=True)
    attempts={};success=0;last=0;aborted=False;bad=0
    def send(j,kw):
        nonlocal last,aborted
        assert not aborted and j==tasks[j['slot']-1] and 1<=j['slot']<=len(tasks)<=b.CAP
        uid=j['request'];claim=LEDGER/(uid+'.claim')
        assert uid not in attempts and not claim.exists()
        with tempfile.NamedTemporaryFile(dir=tdir,delete=False,suffix='.json') as f:
            f.write(json.dumps(kw,ensure_ascii=False).encode('utf8'));tmp=Path(f.name)
        try:
            time.sleep(max(0,last+6-time.monotonic()))
            ident=dict(slot=j['slot'],request=uid,run=out.name,sent=stamp())
            durable(claim,ident,'x')
            durable(out/'attempts.jsonl',ident)
            attempts[uid]=ident;last=time.monotonic()
            try:
                r=hidden([str(curl),'-q','-sS','--retry','0','--resolve',addr,'--max-time','75','--config','-',
                     '-H','Content-Type: application/json','--data-binary','@'+str(tmp),'-w','\n%{http_code}',
                     g.url+'/chat/completions'],input=('header = "Authorization: Bearer '+token+'"\n').encode(),
                     capture_output=True,check=False,timeout=85)
                if r.returncode:
                    durable(out/'calls.jsonl',dict(**ident,transport=r.returncode))
                    raise ValueError('transport')
                body,status=r.stdout.rsplit(b'\n',1)
                if status!=b'200':
                    durable(out/'calls.jsonl',dict(**ident,status=int(status)))
                    if status==b'429':last+=61
                    if status in (b'401',b'403',b'404',b'400'):aborted=True
                    raise ValueError('gateway')
                v=json.loads(body)
                raw=(v.get('choices') or [{}])[0].get('message',{}).get('content')
                receipt=dict(**ident,status=200,model=v.get('model'),response_id=v.get('id'),usage=v.get('usage'),raw=raw)
                durable(out/'calls.jsonl',receipt)
                if v.get('model')!=g.model:
                    aborted=True
                    raise ValueError('unapproved model')
                return NS(choices=[NS(message=NS(content=raw))])
            except (TimeoutError,sp.TimeoutExpired,OSError):
                durable(out/'calls.jsonl',dict(**ident,transport='failed'))
                raise ValueError('transport') from None
        finally:
            tmp.unlink(missing_ok=True)
    print('Bound J, seed 42. Cap',b.CAP,'slots',len(tasks),'no retries.',flush=True)
    for j in tasks:
        uid=j['request']
        if (LEDGER/(uid+'.claim')).exists():continue
        if aborted or bad>=3:break
        try:
            scores,reason,err=b.grade(sc,j,send)
            if err or scores is None:raise ValueError('official response invalid')
            assert uid in attempts
            durable(out/'scores.jsonl',dict(**attempts[uid],scores=scores,reason=reason))
            success+=1;bad=0
        except (RuntimeError,ValueError,OSError) as e:
            if uid not in attempts:raise RuntimeError('blocked before sending') from None
            durable(out/'failures.jsonl',dict(**attempts[uid],failure=type(e).__name__))
            bad+=1
        if len(attempts)%8==0 or len(attempts)==1 or bad:
            print(stamp(),len(attempts),'accepted',success,'consecutive failures',bad,flush=True)
    total=len(list(LEDGER.glob('*.claim')))
    assert total<=a['planned'] and len(attempts)<=total
    write(out/'finished.json',dict(api=len(attempts),valid=success,failed=len(attempts)-success,spent=total,
          cap=b.CAP,aborted=aborted,not_sent=a['planned']-total,updates=0))
    print('end',stamp(),len(attempts),success,'slots still empty',len(tasks)-total,flush=True)
    if aborted or total<a['planned']:raise RuntimeError('provider interrupted, inspect ledger before continuing')

def launch(name,source):
    assert __debug__ and sys.platform=='win32' and re.fullmatch('third_grade[0-9]{2}',name)
    assert re.fullmatch('budget[0-9]{2}',source)
    out=ROOT/name;out.mkdir()
    dst=out/'code';dst.mkdir()
    for p in DIR.glob('*.py'):shutil.copyfile(p,dst/p.name)
    meta=dict(module='judge_live',args=[source],started=stamp(),api=None,api_limit=b.CAP,retries=0,
       plans={p.name:sha(p) for p in ROOT.glob('*.md')},code={p.name:sha(p) for p in dst.iterdir()})
    write(out/'launch.json',meta);write(out/'status.json',dict(status='running',time=stamp()))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1',PYTHONHASHSEED='0',PYTHONUTF8='1',PYTHONIOENCODING='utf-8',
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             PYTHONPATH=str(Path('.codex_tmp/diagnosis_probe_deps').resolve()))
    rc=1
    with (out/'run.log').open('xb') as fp:
        rc=sp.run([sys.executable,'-B','-X','utf8','-u','-m',__package__+'.judge_live','--hidden',name,source],
               creationflags=sp.CREATE_NO_WINDOW,env=env,stdin=sp.DEVNULL,stdout=fp,stderr=sp.STDOUT).returncode
    sent=rows(out/'attempts.jsonl') if (out/'attempts.jsonl').exists() else []
    meta['api']=len(sent);write(out/'config.json',meta)
    final=dict(status='failed' if rc else 'done',code=rc,finish=stamp(),api=len(sent),
              files={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='status.json'})
    (out/'status.json').write_text(json.dumps(final,ensure_ascii=False,indent=2),'utf8')
    print(name,rc,'API',len(sent),(out/'run.log').read_text('utf8',errors='replace')[-380:])
    return rc
if __name__=='__main__':
    if sys.argv[1:2]==['--hidden']:invoke(ROOT/sys.argv[2],sys.argv[3])
    else:
        assert sys.argv[1]=='--approved-third-J-168-no-retry' and len(sys.argv)==4
        sys.exit(launch(*sys.argv[2:]))
