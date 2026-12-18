"""Use the campus network's DNS for the BUPT gateway only. Keep HTTPS hostname validation."""
from pathlib import Path
import sys,socket,ipaddress,os,ctypes
from unittest.mock import patch
from ..tutor_admit.dk import main,P
from ..tutor_admit.assess import judge
from ..tutor_repair.task import write
def run(o,stage,interface,server):
    assert os.name=='nt' and not ctypes.windll.kernel32.GetConsoleWindow()
    assert P.url=='https://myai.bupt.edu.cn/llm-gw/v1'
    sys.path.insert(0,'.codex_tmp/twins_dns_1217')
    import dns.resolver,httpx
    host='myai.bupt.edu.cn'
    resolver=dns.resolver.Resolver(configure=False)
    resolver.nameservers=[server]
    answer=resolver.resolve(host,'A',source=interface,lifetime=10)
    addresses=sorted(set(a.address for a in answer))
    assert len(addresses)==1 and ipaddress.ip_address(addresses[0]) in ipaddress.ip_network('10.0.0.0/8')
    old=socket.getaddrinfo
    def campus(name,*args,**kwargs):
        return old(addresses[0] if name==host else name,*args,**kwargs)
    with patch('socket.getaddrinfo',campus):
        reply=httpx.get(P.url+'/models',timeout=12,trust_env=False,follow_redirects=False)
        assert reply.status_code==401 and 'application/json' in reply.headers['content-type']
        write(o.parent/(o.name+'_network.json'),dict(host=host,dns='WLAN',tls=True,unauthenticated=401,models=1))
        judge(o,stage)
if __name__=='__main__':main(run)
