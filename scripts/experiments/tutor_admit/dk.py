"""Private BUPT-only, append-only JSON task runner for nonofficial research checks."""
import sys,os,ctypes,time,subprocess as sp,json,hashlib,datetime,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from ..longtutor_reeval.judge_provider import PROVIDERS
from ..tutor_repair.task import write,read,rows,add,digest
P=PROVIDERS['bupt']
def now():return datetime.datetime.now().astimezone().isoformat()
def connect():
    from openai import OpenAI
    import httpx
    from unittest.mock import patch
    assert __debug__ and P.url=='https://myai.bupt.edu.cn/llm-gw/v1' and P.model=='deepseek-v4-flash'
    if os.name=='nt':
        assert not ctypes.windll.kernel32.GetConsoleWindow()
        original=sp.run
        def hidden(*a,**kw):
            kw['creationflags']=sp.CREATE_NO_WINDOW
            return original(*a,**kw)
        with patch('subprocess.run',hidden):key=P.key()
    else:key=P.key()
    return OpenAI(base_url=P.url,api_key=key,max_retries=0,timeout=80,
                  http_client=httpx.Client(trust_env=False,timeout=80))
def batch(o,jobs,validate,budget=1200,workers=4):
    o.mkdir();(o/'records').mkdir()
    assert len(jobs)==len({z['k'] for z in jobs})
    for x in jobs:add(o/'jobs.jsonl',x)
    write(o/'config.json',dict(start=now(),url=P.url,model=P.model,temperature=0,thinking='disabled',max_tokens=budget,workers=workers,
        n=len(jobs),attempts=3,code=digest(__file__),inputs=digest(o/'jobs.jsonl')))
    client=connect();lock=threading.Lock()
    def task(job):
        k=job['k'];assert isinstance(k,int)
        for attempt in range(1,4):
            event=dict(k=k,attempt=attempt,start=now())
            stamp=o/'records'/f'{k:05}_{attempt}.json'
            with lock:add(o/'attempts.jsonl',event)
            try:
                result=client.chat.completions.create(model=P.model,messages=job['messages'],temperature=0,
                        max_tokens=budget,response_format={'type':'json_object'},extra_body={'thinking':{'type':'disabled'}})
                event.update(model=result.model,request_id=result.id,usage=result.usage.model_dump() if result.usage else None,
                             content=result.choices[0].message.content,stop=result.choices[0].finish_reason)
                assert event['usage'] and event['stop']=='stop' and 'deepseek-v4-flash' in result.model.lower()
                value=json.loads(event['content']);validate(value,job)
                event.update(ok=True)
            except Exception as e:
                event.update(ok=False,error=type(e).__name__,status=getattr(e,'status_code',None))
            event['end']=now();write(stamp,event)
            with lock:
                add(o/'log.jsonl',{key:v for key,v in event.items() if key!='content'})
                print(k,attempt,event['ok'],event.get('error',''),event.get('status',''),flush=True)
            if event['ok']:return dict(k=k,ok=True,value=value,source=stamp.name)
            if event.get('status') in [400,401,402,403,404]:break
            if attempt<3:time.sleep((22 if event.get('status')==429 else 2)*attempt)
        return dict(k=k,ok=False)
    first=task(jobs[0])
    if not first['ok']:raise RuntimeError('pilot failed; stopped without dispatching remaining jobs')
    with ThreadPoolExecutor(max_workers=workers) as pool:answers=[first,*pool.map(task,jobs[1:])]
    for x in answers:add(o/'answers.jsonl',x)
    logs=rows(o/'log.jsonl')
    assert len(logs)==len(rows(o/'attempts.jsonl'))
    costs={k:sum((x.get('usage') or {}).get(k,0) or 0 for x in logs) for k in ['prompt_tokens','completion_tokens','total_tokens']}
    result=dict(end=now(),calls=len(logs),usage=costs,failed=sum(not x['ok'] for x in answers),unique=len(answers),
               unmetered=sum(not x.get('usage') for x in logs),sha=digest(o/'answers.jsonl'))
    write(o/'done.json',result);print(result,flush=True)
def main(fn):
    if sys.argv[1]=='hidden':
        assert os.name=='nt'
        with open(sys.argv[2]+'.worker.log','x',encoding='utf8') as f:
            sys.exit(sp.run([sys.executable,'-B','-X','utf8','-u','-m',fn.__module__ if fn.__module__!='__main__' else sys.modules['__main__'].__spec__.name,*sys.argv[2:]],creationflags=sp.CREATE_NO_WINDOW,stdout=f,stderr=sp.STDOUT).returncode)
    fn(Path(sys.argv[1]),*sys.argv[2:])
