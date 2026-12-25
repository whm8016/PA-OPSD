"""Archived, resumable IC scoring. One request per unique transcript, no client retries."""
import json,sys,time,threading,ctypes,msvcrt,os
from concurrent.futures import ThreadPoolExecutor
from .prepare import Path,get,many,sha,save,digest,messages,MODEL,URL,SYSTEM

def parse(s):
    r=json.loads(s)
    if not isinstance(r,dict) or not isinstance(r.get('reason'),str) or not r['reason'].strip():
        raise ValueError('reason')
    v=r['correctness_score']
    if r['status']=='scored':
        if type(v)!=int or not 1<=v<=5:raise ValueError('range')
    elif r['status'] not in ('insufficient','no_content') or v is not None:
        raise ValueError('null')
    return r

def run(path,tag,limit):
    from ..dk_teacher128.teacher import service,campus_connection
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
    cfg=get(path/'config.json')
    assert cfg['prompt']==SYSTEM and cfg['endpoint']==URL and cfg['model']==MODEL
    assert all(sha(path/f)==h for f,h in cfg['files'].items())
    lock=(path/'run.lock').open('a+b')
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    out=path/tag
    out.mkdir()
    max_tokens=12288
    save(out/'runtime.json',dict(max_tokens=max_tokens,thinking_requested="disabled",code=sha(Path(__file__))))
    jobs={r['uid']:messages(r['data']) for r in many(path/'jobs.jsonl')}
    assert all(digest(v)==k for k,v in jobs.items()) and len(jobs)==cfg['n']==840
    prev={p.stem for p in path.glob('ic*/**/*.ok')}
    claims=list(path.glob('ic*/**/*.claim'))
    n=len(claims)
    cap=min(cfg['ic_cap'],n+limit)
    assert cfg['ic_cap']+cfg['additional_content']+8<=1000
    gate=threading.Lock()
    at=0; gap=0.42; errors=0; stop=False
    api,g=service()
    assert g.model==MODEL and g.url.rstrip('/')==URL and api.max_retries==0
    def invoke(k):
        nonlocal at,n,gap,errors,stop
        while True:
            with gate:
                if stop or n>=cap:return
                t=time.monotonic()
                if t>=at:
                    n+=1
                    save(out/(k+'.claim'),dict(seq=n,time=time.time(),key=k))
                    at=t+gap
                    break
            time.sleep(min(1,max(.01,at-t)))
        try:
            resp=api.chat.completions.create(model=MODEL,messages=jobs[k],temperature=0,max_tokens=max_tokens,timeout=480,
                extra_body={'thinking':{'type':'disabled'}},response_format={'type':'json_object'})
            save(out/(k+'.json'),resp.model_dump(mode='json'))
            assert resp.model==MODEL
            if resp.choices[0].finish_reason!='stop':
                raise OverflowError('incomplete')
            result=parse(resp.choices[0].message.content)
            save(out/(k+'.ok'),result)
            with gate:prev.add(k)
        except Exception as exc:
            status=getattr(exc,'status_code',None)
            save(out/(k+'.error'),dict(code=status,kind=type(exc).__name__))
            with gate:
                errors+=1
                if status==429:
                    gap=2.25
                    at=time.monotonic()+65
                if status in (400,401,403,404) or (errors>=6 and errors*3>n-len(claims)):stop=True
        with gate:
            print(n,len(prev),errors,time.strftime('%H:%M:%S'),flush=True)
    with api,campus_connection(),ThreadPoolExecutor(24) as pool:
        seen={p.stem for p in claims}
        todo=sorted((k for k in jobs if k not in prev),key=lambda k:k in seen)
        list(pool.map(invoke,todo[:max(0,cap-n)]))
    save(out/'state.json',dict(calls=n,valid=len(prev),errors=errors,stopped=stop,code=sha(Path(__file__))))
    lock.close()
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
