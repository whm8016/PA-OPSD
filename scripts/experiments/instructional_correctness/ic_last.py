"""Recover a single persistent timeout with the same request and a longer wait."""
import sys,time,ctypes,msvcrt
from .ic_pair import *
from ..dk_teacher128.teacher import service,campus_connection
def run_last(out):
    fr=out.parent/'prep01'
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    lock=(fr/'lock').open('a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    c=get(fr/'config.json')
    assert all(sha(Path(p))==h for p,h in c['files'].items())
    n=len(list(out.parent.glob('call*/*.claim')))
    done={t.stem for t in out.parent.glob('call*/*.ok')}
    missing=[x for x in many(fr/'jobs.jsonl') if x['uid'] not in done]
    assert len(missing)==1 and n<LIMIT
    x=missing[0];k=x['uid']
    assert x['task']=='new' and k==digest(x['messages'])
    save(out/'config.json',dict(job=k,timeout=360,model=MODEL,endpoint=URL,max_tokens=12288,temperature=0,source=sha(Path(__file__))))
    client,g=service()
    assert client.max_retries==0 and g.model==MODEL and g.url.rstrip('/')==URL
    save(out/(k+'.claim'),dict(seq=n+1,time=time.time()))
    try:
        with client,campus_connection():
            resp=client.chat.completions.create(model=MODEL,messages=x['messages'],temperature=0,max_tokens=12288,timeout=360,
                extra_body={'thinking':{'type':'disabled'}},response_format={'type':'json_object'})
        save(out/(k+'.json'),resp.model_dump(mode='json'))
        assert resp.model==MODEL and resp.choices[0].finish_reason=='stop'
        save(out/(k+'.ok'),judge.parse(resp.choices[0].message.content))
    except Exception as e:
        save(out/(k+'.error'),dict(kind=type(e).__name__,code=getattr(e,'status_code',None)))
    save(out/'status.json',dict(calls=1,done=int((out/(k+'.ok')).exists())))
    print(get(out/'status.json'))
    lock.close()
if __name__=='__main__':run_last(Path(sys.argv[1]))
