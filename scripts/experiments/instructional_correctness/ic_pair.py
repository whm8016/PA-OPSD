"""Matched single-reply IC rubrics. Offline binding and bounded, resumable evaluation."""
from .prepare import SYSTEM,MODEL,URL,get,many,digest,sha,save,write,pack
from . import ic_math_v2 as math,ic_history_v2 as history,judge
from pathlib import Path
import sys,time,threading,random,ctypes,msvcrt
from concurrent.futures import ThreadPoolExecutor
B=Path('outputs/pa_opsd')
SRC=B/'harness_ic_v4_20261223_r1/bind01'
V5=B/'harness_v5_20261223_r1'
LIMIT=460
def prepare(out):
    inputs=[SRC/'jobs.jsonl',SRC/'panel.jsonl',V5/'analysis01/rows.jsonl',V5/'candidate02/dev.jsonl']
    for key,p in zip(('jobs','panel'),inputs):
        assert sha(p)==get(SRC/'status.json')[key]
    jobs,panel,raw,candidates=map(many,inputs)
    panels={};requests={}
    for arm in ['full','candidate']:
        sel=sorted([r for r in raw if r['arm']==arm],key=lambda x:x['i'])
        assert len(sel)==140 and len(set(x['id'] for x in sel))==140
        records=[]
        for i,(x,y,a,b) in enumerate(zip(sel,jobs,panel,candidates,strict=True),1):
            assert a['id']==x['id']==b['id'] and a['i']==x['i']==i and a['uid']==y['uid']
            data=dict(y['data'],HISTORY=x['history'],MODEL=x['reply'])
            assert data['QUESTION']=='当前题\n'+x['current'].split('知识点:')[0].strip()
            if arm=='full':assert data==y['data']
            else:
                import json
                card=json.loads(b['public'][1]['content'].split('学情记录\n')[1].splitlines()[0])
                assert data['HISTORY']==card['可引用历史'] and x['positions']==b['positions']
            index={}
            for k,system in [('old',SYSTEM),('new',math.SYSTEM),('history',history.SYSTEM)]:
                args={a:b for a,b in data.items() if k!='history' or a!='GOLD'}
                msg=[dict(role='system',content=system),dict(role='user',content=pack(args))]
                uid=digest(msg)
                if arm=='full' and k=='old':assert uid==y['uid']
                index[k]=uid
                requests[uid]=dict(uid=uid,task=k,messages=msg,size=len(x['history']))
            records.append(dict(i=i,id=x['id'],arm=arm,keys=index))
        panels[arm]=records
    assert len(requests)==426
    task=list(requests.values());random.Random(42).shuffle(task)
    write(out/'jobs.jsonl',task);write(out/'panel.jsonl',panels['full']+panels['candidate'])
    save(out/'config.json',dict(model=MODEL,endpoint=URL,cap=LIMIT,n=len(task),seed=42,temperature=0,
        max_tokens=2500,thinking='disabled',code=sha(Path(__file__)),files={str(p):sha(p) for p in inputs+[out/'jobs.jsonl',out/'panel.jsonl',Path(history.__file__),Path(math.__file__),Path(judge.__file__)]}))
    print(len(task))
def run(out,fr,limit):
    from ..dk_teacher128.teacher import service,campus_connection
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
    c=get(fr/'config.json')
    assert (c['model'],c['endpoint'],c['cap'])==(MODEL,URL,LIMIT) and all(sha(Path(p))==h for p,h in c['files'].items())
    lock=(fr/'lock').open('a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    paths=list(out.parent.glob('call*/**/*.claim'))
    valid={p.stem for p in out.parent.glob('call*/**/*.ok')}
    jobs=[x for x in many(fr/'jobs.jsonl') if x['uid'] not in valid]
    jobs.sort(key=lambda x:x['uid'] in {p.stem for p in paths})
    jobs=jobs[:min(limit,LIMIT-len(paths))]
    assert all(digest(x['messages'])==x['uid'] for x in jobs)
    save(out/'config.json',dict(start=len(paths),todo=[x['uid'] for x in jobs],run=sha(Path(__file__)),freeze=sha(fr/'config.json')))
    gate=threading.Lock();n=err=done=0;stop=False;at=0
    client,g=service()
    assert client.max_retries==0 and g.model==MODEL and g.url.rstrip('/')==URL
    def call(x):
        nonlocal n,err,done,at,stop
        k=x['uid']
        with gate:
            if stop:return
            time.sleep(max(0,at-time.monotonic()))
            at=time.monotonic()+0.42
            n+=1;save(out/(k+'.claim'),dict(seq=n+len(paths),time=time.time()))
        try:
            response=client.chat.completions.create(model=MODEL,messages=x['messages'],temperature=0,max_tokens=c['max_tokens'],timeout=120,
                extra_body={'thinking':{'type':'disabled'}},response_format={'type':'json_object'})
            save(out/(k+'.json'),response.model_dump(mode='json'))
            assert response.model==MODEL and response.choices[0].finish_reason=='stop'
            txt=response.choices[0].message.content
            r=history.parse(txt,[None]*x['size']) if x['task']=='history' else judge.parse(txt)
            save(out/(k+'.ok'),r)
            with gate:done+=1
        except Exception as e:
            status=getattr(e,'status_code',None)
            save(out/(k+'.error'),dict(kind=type(e).__name__,code=status))
            with gate:
                err+=1
                if status in (400,401,403,404,429) or (err>=6 and err*3>n):stop=True
        with gate:print(n,done,err,round(time.time()),flush=True)
    with client,campus_connection(),ThreadPoolExecutor(12) as pool:list(pool.map(call,jobs))
    save(out/'status.json',dict(calls=n,done=done,errors=err,stopped=stop))
    lock.close()
if __name__=='__main__':
    out=Path(sys.argv[1])
    if sys.argv[2]=='prepare':prepare(out)
    else:run(out,out.parent/sys.argv[2],int(sys.argv[3]))
