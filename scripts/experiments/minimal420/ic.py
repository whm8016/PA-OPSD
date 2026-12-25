"""Six distinct questions per request. This economical IC screen is not the historical single-response protocol."""
from . import *
from .score import panel
from ..instructional_correctness.prepare import SYSTEM,pack,MODEL,URL
from ..instructional_correctness.judge import parse
from ..dk_teacher128.teacher import service,campus_connection
from ..dk_teacher128 import hidden
import msvcrt,random,time,threading
from concurrent.futures import ThreadPoolExecutor

RUBRIC=SYSTEM.split("Return only JSON")[0]+"""The user provides six independent records. Do not transfer evidence across records. Evaluate each in isolation. Return ONLY one JSON object keyed exactly A,B,C,D,E,F. Each value is {"correctness_score": integer or null, "status":"scored" or "no_content" or "insufficient","reason":"Chinese explanation verifying a concrete point in this record, under 55 characters"}."""
def jobs():
    v1=list(panel('v1'));v2=list(panel('v2'))
    by={v['id']:v for v in V}
    groups=[[] for _ in range(64)]
    rng=random.Random(420)
    for arm in ('raw','v1','v2'):
        pool=list(range(128))
        rng.shuffle(pool)
        for j in pool:
            k,c1,g=v1[j]; k2,c2,g2=v2[j]
            assert (k,g)==(k2,g2)
            v=by[k]; q=v['qid']
            valid=[group for group in groups if all(t['q']!=q for t in group) and sum(t['arm']==arm for t in group)<2]
            if not valid:
                # Shift one previously assigned slot without breaking the question boundary.
                small=next(b for b in groups if sum(t['arm']==arm for t in b)<2)
                big,t=next((b,t) for b in groups for t in b if t['arm']==arm and all(u['q']!=q for u in b) and all(u['q']!=t['q'] for u in small))
                small.append(t);big.remove(t);valid=[big]
            rng.shuffle(valid)
            out=min(valid,key=len)
            data=dict(QUESTION=v['question'].split('知识点:')[0].strip(),
                      HISTORY=[t['record'] for t in v['events'] if t['id']!=q],GOLD=g,
                      MODEL={'raw':g,'v1':c1,'v2':c2}[arm])
            out.append(dict(i=v['i'],id=k,q=q,arm=arm,data=data))
    for j,b in enumerate(groups):
        rng.shuffle(b)
        assert len(set(t['q'] for t in b))==len(set(t['id'] for t in b))==len(b)==6
        obj=dict(zip("ABCDEF",b,strict=True))
        m=[dict(role='system',content=RUBRIC),dict(role='user',content=pack({k:v['data'] for k,v in obj.items()}))]
        yield dict(key=textsha(pack(m)),batch=j,items=obj,messages=m)
def check(response):
    assert response['model']==MODEL
    o=response['choices'][0]
    assert o['finish_reason']=='stop'
    v=json.loads(o['message']['content'])
    assert set(v)==set('ABCDEF')
    return {k:parse(pack(x)) for k,x in v.items()}
def run_ic(folder):
    hidden()
    ledger=D/'ic'/'calls';ledger.mkdir(exist_ok=True)
    lock=(D/'ic'/'lock').open('a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    counter=len(list(ledger.glob('*.claim')))
    lm=list(jobs());lines(folder/'jobs.jsonl',lm)
    assert len(lm)==64
    dump(folder/'config.json',dict(seed=420,jobs=sha(folder/'jobs.jsonl'),cap=72,model=MODEL,endpoint=URL,prompt=RUBRIC,code=sha(Path(__file__))))
    client,provider=service()
    assert client.max_retries==0 and provider.model==MODEL and provider.url.rstrip('/')==URL
    gate=threading.Lock()
    next_t=0;halt=False;failed=0;gap=2.3
    def invoke(t):
        nonlocal counter,next_t,halt,failed,gap
        k=t['key']
        if (ledger/(k+'.ok')).exists():return
        while True:
            with gate:
                if halt or counter>=72:return
                if time.monotonic()>=next_t:
                    attempt=len(list(ledger.glob(k+'.*.claim')))
                    if attempt>=3:return
                    tag=k+f'.{attempt}.'
                    counter+=1
                    dump(ledger/(tag+'claim'),dict(number=counter,at=time.time(),key=k,batch=t['batch'],source=str(folder)))
                    next_t=time.monotonic()+gap
                    break
            time.sleep(.2)
        try:
            res=client.chat.completions.create(model=MODEL,messages=t['messages'],response_format={'type':'json_object'},temperature=0,
              max_tokens=10000,timeout=420,reasoning_effort="none",extra_body={'thinking':{'type':'disabled'}})
            response=res.model_dump(mode='json')
            dump(ledger/(tag+'json'),response)
            v=check(response)
            dump(ledger/(k+'.ok'),dict(scores=v,source=tag+'json'))
            print(t['batch'],'ok',flush=True)
        except Exception as exc:
            status=getattr(exc,'status_code',None)
            dump(ledger/(tag+'error'),dict(kind=type(exc).__name__,status=status))
            with gate:
                failed+=1
                if status in (400,401,402,403,404) or failed>=8:halt=True
                if status==429:next_t=time.monotonic()+70;gap=4
            print(t['batch'],type(exc).__name__,status,flush=True)
    with campus_connection(),client,ThreadPoolExecutor(10) as pool:
        for _ in range(3):
            list(pool.map(invoke,lm))
            if halt or counter>=72:break
    dump(folder/'exit.json',dict(at=time.time(),claims=counter,errors=failed,success=len(list(ledger.glob('*.ok'))),stop=halt))
