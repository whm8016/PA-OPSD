"""BUPT transport with immutable, task-wide budget claims and no hidden retries."""
from . import *
import sys,os,time,subprocess,msvcrt,threading,datetime,re,collections,functools
from concurrent.futures import ThreadPoolExecutor
import httpx
from ..dk_teacher128.teacher import service,campus_connection

def consumed():
    return sorted((R/'calls').glob('*/*.claim'))

def attempts(tag,i):
    return sorted((R/'calls').glob(f'{tag}_*/{i:03d}.claim'))

def resolve(tag,job):
    for f in reversed(attempts(tag,job['i'])):
        claim=read(f)
        if claim['job']!=digest(job):continue
        g=f.with_suffix('.json')
        if not g.exists():continue
        obj=read(g)
        if obj['model']!=MODEL:continue
        m=obj['choices'][0]
        if m['finish_reason']=='stop' and m['message']['content']:
            return g,m['message']['content'].strip()
    return None,None

@functools.lru_cache(maxsize=2)
def blind_inputs(tag):
    path=R/tag
    record=read(path/'manifest.json')
    for name,key in [('map','mapping'),('texts','texts')]:
        assert sha(path/(name+'.jsonl'))==record[key]
    return {v['i']:(v,w) for v,w in zip(rows(path/'map.jsonl'),rows(path/'texts.jsonl'),strict=True)}

def complete(tag,job):
    # A "stop" response may still be invalid JSON. Retain the invalid attempt, and only
    # resend the identical job when no usable verdict was returned. No label-based retries.
    path,s=resolve(tag,job)
    if not path or not s:return False
    if tag.startswith('blind'):
        from .judge import unpack
        m,t=blind_inputs(tag)[job['i']]
        assert m['i']==t['i']==job['i']
        try:unpack(s,m,t)
        except (AssertionError,ValueError,KeyError,TypeError,AttributeError):return False
    return True

def getjobs(tag):
    assert re.fullmatch(r'[a-z][a-z0-9]+',tag)
    p=R/('source01' if tag=='author' else tag)/('author.jsonl' if tag=='author' else 'jobs.jsonl')
    assert read(p.parent/'manifest.json')['jobs']==sha(p)
    js=rows(p)
    assert len(js)<=128 and len(set(v['i'] for v in js))==len(js)
    assert all(1<=v['i']<=128 and v['max_tokens']<=6144 for v in js)
    return js

def summary():
    stats=collections.defaultdict(collections.Counter)
    for f in consumed():
        k=f.parent.name
        a=stats[k]
        a['calls']+=1
        if f.with_suffix('.error').exists():a['failed']+=1
        if f.with_suffix('.json').exists():
            d=read(f.with_suffix('.json'))
            a['received']+=1
            a[d['choices'][0]['finish_reason']]+=1
            for token in ['prompt_tokens','completion_tokens','total_tokens','prompt_cache_hit_tokens']:
                a[token]+=d['usage'].get(token,0) or 0
    return dict(stats)

def read_stream(stream,expected):
    """Retain the concatenated answer bytes as decoded by the SDK, never complete a partial judgement."""
    answer=[];reason=None;stats={};seen=False;events=0
    for chunk in stream:
        events+=1
        if chunk.model:
            assert chunk.model==expected
            seen=True
        if chunk.usage is not None:
            stats=chunk.usage.model_dump(mode='json')
        for part in chunk.choices:
            assert part.index==0
            text=part.delta.content if part.delta else None
            if text:answer.append(text)
            if part.finish_reason:
                assert reason is None or reason==part.finish_reason
                reason=part.finish_reason
    assert seen
    return dict(model=expected,events=events,usage=stats,choices=[dict(
        finish_reason=reason or 'stream_incomplete',message=dict(role='assistant',content=''.join(answer)))])

def run(tag,folder):
    hidden()
    lockfile=(R/'calls.lock').open('a+b')
    msvcrt.locking(lockfile.fileno(),msvcrt.LK_NBLCK,1)
    work=R/'calls'/folder
    jobs=getjobs(tag)
    client,g=service()
    # Preserve the messages. Audit can consume the token limit without ever emitting a complete verdict.
    audit=tag.startswith('blind')
    streaming=audit and os.environ.get('RELIABLE_STREAM','0')=='1'
    workers=4 if audit else 3
    limit=16384 if audit else 2048
    timeout=600 if audit else 150
    client=client.with_options(timeout=timeout)
    assert client.max_retries==0 and g.model==MODEL and g.url.rstrip('/')==URL
    unfinished=[j for j in jobs if not complete(tag,j)]
    # Process less retried records first after a gateway interruption.
    # The decision here only uses technical completion. Content and scores are not consulted.
    ceiling=5 if streaming else 3
    todo=sorted([j for j in unfinished if len(attempts(tag,j['i']))<ceiling],
                key=lambda j:len(attempts(tag,j['i'])))
    reserve=128 if tag=='blind1' else 256 if tag=='author' else 0
    assert len(unfinished)+len(consumed())+reserve<=cap_for(tag)
    proven=(tag in ('blind2','blind3','blind5') and len(todo)<20 and
            sum(complete('blind2',x) for x in getjobs('blind2'))>=120 and
            all(complete('blind1',x) for x in getjobs('blind1')))
    print('starting',folder,'pending',len(todo),'claimed',len(consumed()),flush=True)
    dump(work/'batch.json',dict(jobs=[z['i'] for z in todo],total_claims=len(consumed()),config=sha(SRC/'requests.py'),
                      known_cap=cap_for(tag),request_file=digest(jobs),time=time.time(),uid_sent=False,
                      actual_max_tokens=limit,workers=workers,timeout=timeout,reserve=reserve,
                      unfinished=len(unfinished),order='fewest_attempts_first',stream=streaming,per_job_max=ceiling,
                      previous_valid_reads=proven))
    alarm=threading.Event()
    mu=threading.Lock()
    at=0.
    failures=[]
    def call(j):
        nonlocal at
        i=j['i']
        with mu:
            if alarm.is_set() or (R/'pause').exists(): return False
            time.sleep(max(0.,at-time.monotonic()))
            if alarm.is_set() or (R/'pause').exists(): return False
            base=work/f'{i:03d}'
            prev=attempts(tag,i)
            assert len(consumed())<cap_for(tag) and len(prev)<ceiling and not complete(tag,j)
            dump(base.with_suffix('.claim'),dict(job=digest(j),i=i,model=g.model,endpoint=g.url,
                 temperature=0,thinking='disabled',max_tokens=limit,time=time.time(),prior=len(prev),stream=streaming))
            at=time.monotonic()+3.12
        try:
            kwargs=dict(messages=j['messages'],model=g.model,temperature=0,
                max_tokens=limit,extra_body={'thinking':{'type':'disabled'}})
            if streaming:
                with client.chat.completions.create(**kwargs,stream=True,stream_options={'include_usage':True}) as response:
                    obj=read_stream(response,g.model)
            else:
                obj=client.chat.completions.create(**kwargs).model_dump(mode='json')
            assert obj['model']==g.model
            c=obj['choices'][0]
            dump(base.with_suffix('.json'),obj)
            print(i,c['finish_reason'],len(c['message']['content'] or ''),obj['usage'].get('total_tokens'),flush=True)
            return bool(c['message']['content'] and c['finish_reason']=='stop')
        except Exception as e:
            status=getattr(e,'status_code',None)
            dump(base.with_suffix('.error'),dict(status=status,typ=type(e).__name__,time=time.time()))
            print(i,'failed',type(e).__name__,status,flush=True)
            with mu:
                failures.append(time.time())
                at=max(at,time.monotonic()+30)
                if status in (401,403,402,400,429) or (len(failures)>=2 and time.time()-failures[-2]<90):alarm.set()
            return False
    if todo:
        with campus_connection(),ThreadPoolExecutor(workers) as pool:
            assert httpx.head('https://myai.bupt.edu.cn/',trust_env=False,timeout=12).status_code==200
            if proven:
                list(pool.map(call,todo))
            elif call(todo[0]):
                list(pool.map(call,todo[1:]))
    pending=[j['i'] for j in jobs if not complete(tag,j)]
    dump(work/'exit.json',dict(missing=pending,counts=summary(),time=time.time()))
    print('pending',pending,'counts',summary())

def start(tag):
    assert __debug__ and tag.isalnum()
    jobs=getjobs(tag)
    assert len(consumed())+sum(not complete(tag,j) for j in jobs)<=cap_for(tag)
    folder=tag+'_'+datetime.datetime.now().strftime('%H%M%S_%f')
    dest=R/'calls'/folder
    dest.mkdir(parents=True)
    with (dest/'run.log').open('xb') as out:
        p=subprocess.Popen([sys.executable,'-B','-u','-X','utf8','-m',__package__+'.requests','run',tag,folder],
            stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW,
            env={**os.environ,'PYTHONHASHSEED':'0','PYTHONUTF8':'1'})
    dump(dest/'start.json',dict(pid=p.pid,tag=tag,folder=folder))
    print(dest,p.pid)

if __name__=='__main__':
    if sys.argv[1]=='start':start(sys.argv[2])
    elif sys.argv[1]=='run':run(*sys.argv[2:])
    elif sys.argv[1]=='status':print(summary())
    else:raise ValueError('mode')
