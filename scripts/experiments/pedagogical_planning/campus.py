"""One-process campus DNS for the already approved jobs. Hostname, TLS and scorer are unchanged."""
from .common import *
from .judging_gate import inspect
from .judging_check import index,optional
import socket,ipaddress,ssl,certifi,subprocess as sp,ctypes,time,runpy
from unittest.mock import patch
HOST='myai.bupt.edu.cn'
def route(out,interface,ns):
    assert os.name=='nt' and not ctypes.windll.kernel32.GetConsoleWindow()
    sys.path.insert(0,str(PROJECT/'.codex_tmp/twins_dns_1217'))
    import dns.resolver
    resolver=dns.resolver.Resolver(configure=False)
    resolver.nameservers=[ns]
    assert ipaddress.ip_address(ns) in ipaddress.ip_network('10.0.0.0/8')
    assert ipaddress.ip_address(interface) in ipaddress.ip_network('10.0.0.0/8')
    result=resolver.resolve(HOST,'A',source=interface,lifetime=10)
    addresses=sorted({v.address for v in result})
    assert len(addresses)==1 and ipaddress.ip_address(addresses[0]) in ipaddress.ip_network('10.0.0.0/8')
    address=addresses[0]
    old=socket.getaddrinfo
    def on_campus(name,*a,**kw):
        return old(address if name in [HOST,HOST.encode('ascii')] else name,*a,**kw)
    # Strict TLS including certificate chain and the original DNS name. No request body, no key.
    context=ssl.create_default_context(cafile=certifi.where())
    assert context.check_hostname and context.verify_mode==ssl.CERT_REQUIRED
    with patch('socket.getaddrinfo',on_campus):
        with socket.create_connection((HOST,443),timeout=10) as tcp,context.wrap_socket(tcp,server_hostname=HOST) as tls:
            assert tls.getpeername()[0]==address
            rec=dict(host=HOST,ip=address,ttl=result.rrset.ttl,certificate=hashlib.sha256(tls.getpeercert(True)).hexdigest(),
                   tls=tls.version(),expiry=tls.getpeercert()['notAfter'],time=now(),requests=0,api=0,verified=True)
            write(out/'network.json',rec)
    print('TLS verified',HOST,rec['tls'],rec['expiry'],flush=True)
    return on_campus
def checked(out,approval):
    grant=load(pin(approval));jobs,links,cfg=inspect(grant['source'])
    assert load(SLOTS/'approved.json')=={k:grant[k] for k in ['config','auth','jobs','cap','retries']}
    assert sha(SLOTS/'config.json')==grant['config'] and sha(SLOTS/'jobs.jsonl')==grant['jobs']
    assert cfg['endpoint']=='https://'+HOST+'/llm-gw/v1' and cfg['cap']==420
    assert cfg['model']=='deepseek-v4-flash' and cfg['retries']==0
    assert sha(SRC/'official_content.py')==cfg['code']==sha(SLOTS/'official_content.py')
    assert load(pin(grant['tech']))['passed'] and load(pin(grant['review']))['blind_locked']
    paused=load(SLOTS/'status.json')
    assert paused['status'] in ('running','failed')
    for p in SLOTS.glob('run*/pid.json'):
        assert (p.parent/'exitcode').exists()
        pid=load(p)['pid']
        # GetExitCodeProcess via OpenProcess. No window and no command interpolation.
        handle=ctypes.windll.kernel32.OpenProcess(0x1000,False,pid)
        if handle:ctypes.windll.kernel32.CloseHandle(handle)
        assert not handle,'previous PID still alive'
    att=index([load(p) for p in (SLOTS/'attempts').glob('*.json')],jobs)
    calls=index(optional('calls'),jobs);failed=index(optional('failed'),jobs);good=index(optional('scores'),jobs)
    assert set(calls)==set(att)==(set(failed)|set(good)) and not set(good)&set(failed)
    assert len(att)<=420 and len(att)>0 and len(jobs)==420
    assert all(load(SLOTS/'attempts'/('%03d.json'%k))==a for k,a in att.items())
    before=dict(attempted=sorted(att),successful=sorted(good),failed=sorted(failed),
           remaining=[j for j in cfg['order'] if j not in att],
           files={p.name:sha(p) for p in SLOTS.glob('*.json*')},
           prior=paused,codes=Counter(x.get('error','ok') for x in calls.values()),time=now(),api=0)
    assert len(before['remaining'])+len(before['attempted'])==420
    dump(out/'samples.jsonl',[dict(slot=j,skip=j in att) for j in cfg['order']])
    write(out/'before.json',before)
    print('prior attempts',len(att),'skip them all, remaining',len(before['remaining']),flush=True)
    return before,grant
def run(out,mode,approval,interface,ns,*more):
    assert mode in ('check','resume')
    before,grant=checked(out,approval)
    dns=route(out,interface,ns)
    if mode=='check':
        write(out/'verified.json',dict(approval=approval,remaining=len(before['remaining']),tls=True,api=0))
        return
    check,name=more
    assert re.fullmatch('run[0-9]{2}',name)
    assert load(pin(check))['tls'] and load(pin(check))['approval']==approval
    assert load(pin(check,'before.json'))['attempted']==before['attempted']
    assert load(pin(check,'network.json'))['certificate']==load(out/'network.json')['certificate']
    d=SLOTS/name;d.mkdir()
    shutil.copyfile(__file__,d/'campus.py')
    write(d/'pid.json',dict(pid=os.getpid(),start=now(),stage=out.name,transport='campus-dns-only'))
    sys.path.insert(0,str(SRC))
    sys.argv=[str(SRC/'official_content.py'),'send',grant['source']]
    rc=1
    try:
        with patch('socket.getaddrinfo',dns):
            runpy.run_path(sys.argv[0],run_name='__main__')
        rc=0
    finally:
        text(d/'exitcode',str(rc))
        sys.stdout.flush()
        shutil.copyfile(out/'run.log',d/'run.log')
        count=len(list((SLOTS/'attempts').glob('*.json')))
        write(out/'verified.json',dict(total=count,prior=len(before['attempted']),api=count-len(before['attempted']),
               ledger=name,exit=rc,approval=approval))
