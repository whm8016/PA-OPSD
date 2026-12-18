"""Review current failures anonymously, without disclosing the candidate pair."""
import ctypes,subprocess as sp,sys,socket,random,json
from unittest.mock import patch
from .source import jobs,check,bank,batch,elements,read,rows,digest,write,Path

def campus(fn):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    sys.path.insert(0,'.codex_tmp/twins_dns_1217')
    import dns.resolver
    query="""(Get-NetIPAddress -InterfaceAlias WLAN -AddressFamily IPv4 | Select-Object -First 1).IPAddress
(Get-DnsClientServerAddress -InterfaceAlias WLAN -AddressFamily IPv4).ServerAddresses"""
    interface,*servers=sp.check_output(['powershell.exe','-NoProfile','-Command',query],creationflags=sp.CREATE_NO_WINDOW).decode('ascii').strip().splitlines()
    res=dns.resolver.Resolver(configure=False);res.nameservers=servers
    target='myai.bupt.edu.cn'
    addr=res.resolve(target,'A',source=interface,lifetime=10)[0].address
    resolve=socket.getaddrinfo
    with patch.object(socket,'getaddrinfo',lambda h,*a,**k:resolve(addr if h==target else h,*a,**k)):
        fn()

def request(o,f):
    sysmsg=jobs(bank())[1][0]['messages'][0]
    people=rows(o.parent/'panel01/fit.jsonl')
    tasks=[]
    for t,v in zip(people,rows(f),strict=True):
        assert all(v[k]==t[k] for k in ['prompt','id','i','prediction'])
        info=dict(context=elements(t),answer=v['content'])
        tasks.append(dict(k=t['i'],messages=[sysmsg,dict(role='user',content=json.dumps(info,ensure_ascii=False))]))
    random.Random(1217).shuffle(tasks)
    campus(lambda:batch(o,tasks,check,budget=3200,workers=4))
    write(o/'bind.json',dict(src=digest(f),tasks=digest(o/'jobs.jsonl'),answers=digest(o/'answers.jsonl')))

if __name__=='__main__':request(Path(sys.argv[1]),Path(sys.argv[2]))
