"""Read only. Verify the assigned resource and the provider's TLS connection, with no generation."""
import sys,ctypes,time,socket,ssl
from .common import *
from ..skill_evolution.transfer import call,opts,host
def main(out,port,address):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    uuid=bind(port)
    state={'port':port,'uuid':uuid,'start':time.time(),'new_calls':0,'hidden':True}
    args=list(opts)+['-o','HostKeyAlias=[gpu.example.invalid]:21592']
    if address!='auto':args+=['-b',address]
    cmd=f"""set -eu
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{uuid}"
date -Is
nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
cd {gpu.FOLDER}/v4cycle02e4_formal
sha256sum input.tgz
tail -n 5 job.log
if test -f exitcode; then cat exitcode; fi"""
    try:
        st=call("ssh",*args,"-p",str(port),host,cmd)
        assert sha(R/"v4cycle02e4_formal/input.tgz") in st
        state["verified"]=True
        state["progress"]=st
    except RuntimeError as e:
        state["verified"]=False
        state["ssh_error"]=str(e)
    dump(out/"channel.json",state)
    print(state,flush=True)
    site='myai.bupt.edu.cn'
    try:
        with socket.create_connection((site,443),timeout=7) as conn:
            with ssl.create_default_context().wrap_socket(conn,server_hostname=site) as ct:
                state['gateway_tls']=ct.version()
    except OSError as e:
        state["gateway_error"]=str(e)
    from ..dk_teacher128.teacher import campus_connection
    try:
        with campus_connection(),socket.create_connection((site,443),timeout=7) as conn:
            with ssl.create_default_context().wrap_socket(conn,server_hostname=site) as ct:
                state['project_tls']=ct.version()
    except OSError as e:
        state["project_error"]=str(e)
    state['end']=time.time()
    dump(out/"status.json",state)
    print(state,flush=True)
if __name__=="__main__":main(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
