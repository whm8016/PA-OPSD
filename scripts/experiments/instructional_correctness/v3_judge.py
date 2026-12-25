"""BUPT one-answer judges. Frozen requests, claim-before-send, no automatic retry."""
from .v3_input import Path,sys,MODEL,URL,CAP,json,many,save,get,pack,sha,digest
import ctypes,msvcrt,threading,time,ssl,socket,collections
from concurrent.futures import ThreadPoolExecutor

def require(x,msg):
    if not x: raise ValueError(msg)

def parse(value,job):
    data=json.loads(job['messages'][1]['content'])
    answer=data['MODEL']
    warnings=[]
    def quote(q,key,needed=True):
        require(isinstance(q,str),'str')
        if not q.strip():
            if needed:warnings.append((key,'empty'))
        elif q not in answer:warnings.append((key,'mismatch'))
    def enum(t,k,choices):require(t[k] in choices.split(),k)
    def note(t,k):require(isinstance(t[k],str) and t[k].strip(),k)
    r=json.loads(value)
    if job['task']=='h':
        require(set(r)=={'claims','links'},'fields')
        valid={z['pos'] for z in data['CARD']['events']}
        for k in ['claims','links']:
            require(type(r[k]) is list,k)
            for j,t in enumerate(r[k]):
                prefix=k+str(j)
                quote(t['quote'],prefix)
                note(t,'reason')
                require(type(t['pos']) is list and all(type(p)is int and p in valid for p in t['pos']),'pos')
                if k=='claims':
                    note(t,'claim')
                    enum(t,'kind','event time outcome method mastery other')
                    enum(t,'status','supported contradicted missing inference uncertain vague')
                    if t['status'] in ['supported','contradicted'] and not t['pos']:warnings.append((prefix,'no event'))
                else:
                    enum(t,'use','useful generic invalid uncertain')
                    quote(t['step'],prefix+'step',t['use']=='useful')
                    if t['use']=='useful' and not t['pos']:warnings.append((prefix,'no link'))
        if bool(r['claims'])!=bool(r['links']):warnings.append(('history','incomplete'))
    else:
        require(set(r)=={'status','score','checks','parts'},'fields')
        enum(r,'status','scored no_content insufficient')
        require(type(r['parts'])is list and len(r['parts'])>=1 and type(r['checks'])is list,'parts')
        if r['status']=='scored':
            require(type(r['score'])is int and 1<=r['score']<=5 and r['checks'],'score')
            if (r['score']<=3)!=any(x['verdict']=='error' for x in r['checks']):warnings.append(('math','inconsistent'))
        else:require(r['score'] is None,'null')
        for i,t in enumerate(r['checks']):
            quote(t['quote'],'check'+str(i))
            enum(t,'verdict','correct minor error uncertain');note(t,'test')
        for i,t in enumerate(r['parts'],1):
            require(t['id']==i,'part order')
            for k in ['leak','next']:
                enum(t,k,'yes no uncertain')
                quote(t[k+'_quote'],k+str(i),t[k]=='yes')
    return dict(result=r,flags=warnings)

def read_ok(root):
    ok={}
    for p in root.glob('call*/*.ok'):
        assert p.stem not in ok
        ok[p.stem]=get(p)
    return ok

def check_freeze(fr):
    c=get(fr/'config.json')
    assert (c['model'],c['endpoint'],c['cap'])==(MODEL,URL,CAP) and all(sha(Path(p))==v for p,v in c['files'].items())
    j=many(fr/'jobs.jsonl')
    assert len({x['uid'] for x in j})==len(j) and all(digest(x['messages'])==x['uid'] for x in j)
    return c,j

def launch(out,fr,tag,maxjobs,workers,delay):
    from ..dk_teacher128.teacher import service,campus_connection
    from ..reliable128.requests import read_stream
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
    root=out.parent
    assert fr.parent==root and out.name.startswith('call') and 1<=workers<=12
    c,alljobs=check_freeze(fr)
    lock=(root/'calls.lock').open('a+b')
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    paths=list(root.glob('call*/*.claim'))
    seqs=sorted(get(p)['seq'] for p in paths)
    assert seqs==list(range(1,len(paths)+1))
    count=collections.Counter(p.stem for p in paths)
    ok=read_ok(root)
    ungraded=[x for x in alljobs if x['uid'] not in ok]
    assert len(paths)+len(ungraded)<=CAP,'Would exceed permitted budget'
    # Quarantine third failures. They stay in the denominator and cannot
    # prevent completing unrelated items, including the other dimension.
    exhausted=[x['uid'] for x in ungraded if count[x['uid']]>=3]
    jobs=[x for x in ungraded if x['tag'] in tag.split('+') and x['uid'] not in exhausted]
    jobs.sort(key=lambda x:count[x['uid']])
    jobs=jobs[:maxjobs]
    retry_budget={x['uid']:12288 if count[x['uid']]>0 else c['max_tokens'] for x in jobs}
    assert not any(count[x['uid']]>=3 for x in jobs)
    print('start',len(paths),'requested',len(jobs),'remaining on panel',len(ungraded),flush=True)
    save(out/'config.json',dict(used=len(paths),todo=[j['uid'] for j in jobs],exhausted=exhausted,code=sha(Path(__file__)),workers=workers,
              delay=delay,timeout=390,stream=True,stream_reader=sha(Path(sys.modules[read_stream.__module__].__file__)),
              retry_max=12288,freeze=sha(fr/'config.json'),base=fr.name))
    if not jobs:
        lock.close();save(out/'status.json',dict(calls=0,done=0));return
    gate=threading.Lock();n=err=done=0;stop=False;at=0
    recent=collections.deque(maxlen=10)
    client,g=service()
    assert client.max_retries==0 and g.model==MODEL and g.url.rstrip('/')==URL
    def send(j):
        nonlocal n,err,done,at,stop
        k=j['uid']
        with gate:
            if stop:return
            time.sleep(max(0,at-time.monotonic()))
            at=time.monotonic()+delay
            n+=1; order=len(paths)+n
            assert order<=CAP
            with (out/(k+'.claim')).open('x',encoding='utf8') as f:
                f.write(pack(dict(uid=k,seq=order,task=j['task'],tag=j['tag'],time=time.time(),max_tokens=retry_budget[k])))
        reason='ok';flags=0
        try:
            with client.chat.completions.create(model=MODEL,messages=j['messages'],temperature=c['temperature'],
              max_tokens=retry_budget[k],timeout=390,extra_body={'thinking':{'type':'disabled'}},
              stream=True,stream_options={'include_usage':True},response_format={'type':'json_object'}) as stream:
                resp=read_stream(stream,MODEL)
            save(out/(k+'.json'),resp)
            require(resp['model']==MODEL and resp['choices'][0]['finish_reason']=='stop','finish or model')
            res=parse(resp['choices'][0]['message']['content'],j)
            save(out/(k+'.ok'),res);flags=len(res['flags'])
            with gate:
                done+=1
                recent.append(0)
        except Exception as e:
            code=getattr(e,'status_code',None)
            reason=type(e).__name__
            detail=str(e)[:80] if type(e) in (ValueError,KeyError,json.JSONDecodeError) else None
            save(out/(k+'.error'),dict(reason=reason,code=code,detail=detail))
            with gate:
                err+=1
                # An isolated broken stream is a failed item, never an automatic
                # retry. Stop on throttling/auth or two recent transport failures.
                recent.append(int(code==504 or 'Timeout' in reason or 'Connection' in reason))
                if (code and code!=504) or sum(recent)>=2 or (err>=4 and err*5>n):stop=True
        with gate: print('seq',order,'local',n,done,err,'flags',flags,'status',reason,'at',round(time.time()),flush=True)
    with client,campus_connection():
        host='myai.bupt.edu.cn'
        for attempt in range(3):
            try:
                with socket.create_connection((host,443),timeout=45) as sock:
                    with ssl.create_default_context().wrap_socket(sock,server_hostname=host) as conn:print('tls',conn.version(),flush=True)
                break
            except (TimeoutError,ConnectionError) as exc:
                print('TLS preflight',attempt,type(exc).__name__,flush=True)
                if attempt==2:raise
        with ThreadPoolExecutor(workers) as pool:list(pool.map(send,jobs))
    save(out/'status.json',dict(calls=n,done=done,errors=err,stopped=stop,total=len(paths)+n))
    lock.close()
if __name__=='__main__':
    out=Path(sys.argv[1])
    launch(out,out.parent/sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),float(sys.argv[6]))
