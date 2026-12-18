"""Fetch only the pinned public base. Whole-file SHA-256 is mandatory before use."""
from concurrent.futures import ThreadPoolExecutor
import sys,hashlib,subprocess as sp,json,os,time,shutil,threading,re
from pathlib import Path
import requests
from ..action_distillation.provenance import digest,verified_base
from ..tutor_repair.task import read,write,add
pin=Path('outputs/pa_opsd/diagnosis_privilege_20261208_r3/data')
cfg=read(pin/'base_verification.json')
rev=cfg['base_revision']
dest=Path('data/models/qwen2.5-7b-instruct-a09a354')
def run(o):
    o.mkdir()
    dest.mkdir(parents=True,exist_ok=True)
    assert shutil.disk_usage(dest).free>18500000000
    write(o/'config.json',cfg)
    start=time.monotonic();lock=threading.Lock()
    bases=['https://www.modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct/resolve/master/','https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/'+rev+'/']
    def record(**v):
        with lock:add(o/'log.jsonl',dict(sec=round(time.monotonic()-start,2),**v))
    def request(name,lo=None,hi=None,total=None):
        headers={'Accept-Encoding':'identity'}
        if lo!=None:headers.update({'Range':f'bytes={lo}-{hi}'})
        for a in range(6):
            j=a%2 if lo!=None else 1-a%2
            try:
                with requests.get(bases[j]+name,headers=headers,timeout=(15,60),stream=True) as r:
                    if lo!=None:
                        assert r.status_code==206
                        cr=r.headers['Content-Range'];assert cr.startswith(f'bytes {lo}-{hi}/')
                        n=int(cr.split('/')[-1]);assert total in [None,n]
                    else:
                        assert r.status_code==200
                        n=None
                    z=r.content
                    assert len(z)==hi-lo+1 if lo!=None else hashlib.sha256(z).hexdigest()==cfg['verified'][name]
                    record(name=name,i=j,lo=lo,n=len(z),attempt=a+1)
                    return z,n
            except Exception as err:
                record(name=name,i=j,lo=lo,error=type(err).__name__,attempt=a+1)
                time.sleep(a+1)
        raise IOError((name,lo))
    def get(piece):
        name,lo,hi,total,p=piece
        if p.exists() and p.stat().st_size==hi-lo+1:return
        z,_=request(name,lo,hi,total)
        with p.open('xb') as h:h.write(z)
    cache=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots'/rev
    for name,h in sorted(cfg['verified'].items(),key=lambda x:x[0].endswith('safetensors')):
        final=dest/name
        if final.exists():
            assert digest(final)==h
            continue
        local=cache/name
        if local.is_file() and digest(local)==h:shutil.copyfile(local,final)
        elif name.endswith('.safetensors'):
            _,n=request(name,0,65)
            assert 1e9<n<5e9
            step=16*1024**2
            paths=[(name,i,min(i+step,n)-1,n,dest/(name+'.part'+str(i))) for i in range(0,n,step)]
            print(name,n,len(paths),flush=True)
            with ThreadPoolExecutor(5) as th:
                for j,_ in enumerate(th.map(get,paths)):
                    if j%20==0:print(j,round(time.monotonic()-start,1),flush=True)
            tmp=dest/(name+'.assembling')
            with tmp.open('xb') as out:
                for *_,path in paths:
                    with path.open('rb') as f:shutil.copyfileobj(f,out)
            assert digest(tmp)==h
            tmp.rename(final)
            for *_,path in paths:
                assert path.resolve().parent==dest.resolve() and path.name.startswith(name+'.part')
                path.unlink()
        else:
            z,_=request(name)
            with final.open('xb') as out:out.write(z)
        assert digest(final)==h
        print('verified',name,flush=True)
    write(o/'verified.json',verified_base(pin,dest))
if __name__=='__main__':
    if sys.argv[1]=='hidden':
        with open(sys.argv[2]+'.worker.log','x',encoding='utf8') as out:
            sys.exit(sp.run([sys.executable,'-B','-X','utf8','-u','-m',__spec__.name,sys.argv[2]],creationflags=sp.CREATE_NO_WINDOW,stdout=out,stderr=sp.STDOUT).returncode)
    run(Path(sys.argv[1]))
