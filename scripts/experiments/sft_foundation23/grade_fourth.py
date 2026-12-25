"""After the outage only the fourth round can receive new Content requests. Keep the original append-only ledger."""
import ctypes,threading,time,sys,socket,ssl,msvcrt
import httpx
from http.client import HTTPSConnection
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
from .common import *
from . import grade
from ..dk_teacher128.grade import budget,deck,service,campus_connection,last,KEYS

TAG="v4cycle02e4"
HOST="myai.bupt.edu.cn"

class ReadyGateway(httpx.BaseTransport):
    """Check TLS on the exact connection used by the SDK. A single HTTP request per connection."""
    def __init__(self):
        self.conn=None
        self.used=False
        for attempt in range(6):
            try:
                self.conn=HTTPSConnection(HOST,443,timeout=15,context=ssl.create_default_context())
                self.conn.connect()
                self.conn.sock.settimeout(360)
                return
            except ssl.SSLCertVerificationError:
                self.close()
                raise
            except OSError as exc:
                self.close()
                print("TLS before submission",type(exc).__name__,attempt,flush=True)
                if attempt==5:raise
                time.sleep(5)
    def close(self):
        if self.conn is not None:self.conn.close()
    def handle_request(self,request):
        assert not self.used and self.conn.sock is not None and request.method=="POST"
        assert str(request.url)=="https://myai.bupt.edu.cn/llm-gw/v1/chat/completions"
        self.used=True
        headers=dict(request.headers)
        headers["accept-encoding"]="identity"
        self.conn.request("POST",request.url.raw_path.decode("ascii"),body=request.content,headers=headers)
        r=self.conn.getresponse()
        return httpx.Response(r.status,headers=r.getheaders(),content=r.read(),request=request)
def scope(calls):
    """Count both transport and parsing failures as attempts. Repeated failures consume the same cap."""
    claims=list(calls.glob("*.claim"))
    old=[p for p in claims if not p.name.startswith(TAG+"_")]
    now=[p for p in claims if p.name.startswith(TAG+"_")]
    assert (len(old),len(set(p.stem.split(".")[0] for p in old)))==(851,816)
    assert len([p for p in old if p.name.startswith("mix01_")])==164
    assert len(now)<=149 and len(claims)<=1000
    extra=len(now)-len(set(p.stem.split(".")[0] for p in now))
    assert extra<=9
    return len(claims),extra

def probe():
    name="myai.bupt.edu.cn"
    for attempt in range(4):
        try:
            with socket.create_connection((name,443),timeout=10) as s:
                with ssl.create_default_context().wrap_socket(s,server_hostname=name) as tls:
                    assert tls.version() in ("TLSv1.2","TLSv1.3")
            return
        except ssl.SSLCertVerificationError:
            raise
        except OSError as exc:
            print("TLS check only",type(exc).__name__,attempt,flush=True)
            if attempt==3:raise
            time.sleep(4)

def execute(directory,cap,prior_extra,batches):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    assert directory==grade.LEDGER and cap==1000 and prior_extra==35
    c=directory/"calls"
    state=threading.local();gate=threading.Lock();halt=threading.Event()
    next_call=0.
    lock=(directory/"monitor.lock").open("a+b")
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    sc,refs=deck.source()
    api,g=service()
    assert api.max_retries==0
    assert read(directory/"config.json")==dict(commit=deck.UPSTREAM,sha=deck.GRADER,helper=deck.HELPER,gold=deck.REFERENCE,
        model=g.model,url=g.url,temperature=0,max_tokens=2500,authorized=1000,extra_cap=35)
    assert scope(c)[0]==budget(c)[0]
    def create(**kw):
        nonlocal next_call
        job=state.job
        assert job["slot"].startswith(TAG+"_") and deck.digest(kw["messages"])==job["key"]
        assert kw["model"]==g.model and kw["temperature"]==0 and kw.pop("max_completion_tokens")==2500
        kw["max_tokens"]=2500
        with gate:
            time.sleep(max(0,next_call-time.monotonic()))
            total,extra=scope(c)
            if halt.is_set() or total>=cap or state.attempt and extra>=9:
                raise RuntimeError("requests halted")
            try:ready=ReadyGateway()
            except BaseException:
                halt.set()
                raise
            claim=c/(state.tag+".claim")
            assert not claim.exists()
            dump(claim,dict(key=job["key"],start=time.time(),model=g.model,slot=job["slot"],seq=total+1))
            next_call=time.monotonic()+2.22
        try:
            # Use one verified TLS connection per request after VPN changes. Do not reuse stale sockets.
            with httpx.Client(trust_env=False,timeout=360,transport=ready,follow_redirects=False) as transport:
                client=api.with_options(max_retries=0,http_client=transport,timeout=360)
                v=client.chat.completions.create(**kw,extra_body={"thinking":{"type":"disabled"}})
            dump(c/(state.tag+".json"),v.model_dump(mode='json'))
            assert v.model==g.model
            return v
        except Exception as exc:
            halt.set()
            dump(c/(state.tag+".error"),dict(status=getattr(exc,"status_code",None),error=type(exc).__name__))
            raise RuntimeError("Transport failure, stopped queue") from None
    def invoke(j):
        if halt.is_set() or last(j,c).get("scores") is not None:return
        state.job=j
        state.attempt=len(list(c.glob(j["slot"]+".*.claim")))
        state.tag=j["slot"]+f".{state.attempt:02}"
        try:
            scores,reason,error=sc._grade_content_with_gpt(sc.GradeConfig(g.model,0,2500,1,False),j["pred"],j["gold"])
        except Exception as exc:
            scores,reason,error=None,None,type(exc).__name__
        if not (c/(state.tag+".claim")).exists():
            return
        assert scores is None or set(scores)==set(KEYS)
        dump(c/(state.tag+".score"),dict(slot=j["slot"],key=j["key"],scores=scores,reason=reason,error=error))
        print(j["slot"],scores,flush=True)
    try:
        with patch.object(sys.modules["openai_helper"],"_get_openai_client",
            lambda *a,**kw:NS(chat=NS(completions=NS(create=create)))),ThreadPoolExecutor(3) as pool:
            probe()
            for arm,jobs in batches(sc,refs):
                assert arm==TAG and len(jobs)<=140
                if jobs:
                    invoke(jobs[0])
                    if halt.is_set():raise RuntimeError("Transport failure on first request")
                for turn in range(4):
                    todo=[j for j in jobs if not last(j,c).get("scores")]
                    if not todo:break
                    left=1000-scope(c)[0]
                    if len(todo)>left:raise RuntimeError("Insufficient approved total")
                    for start in range(0,len(todo),12):
                        probe()
                        list(pool.map(invoke,todo[start:start+12]))
                        if halt.is_set():raise RuntimeError("Transport failure, stopped queue")
                    if any(not last(j,c).get("scores") for j in jobs):time.sleep(10)
                assert all(last(j,c).get("scores") for j in jobs)
    finally:
        api.close()
        lock.close()

def main(out):
    assert not (grade.LEDGER/"final_group.json").exists()
    before=scope(grade.LEDGER/"calls")
    mix=R/"grade04/mix01/mix01.results.jsonl"
    assert read(mix.with_name("mix01.verified.json"))["sha"]==sha(mix)
    x=read(R/(TAG+"_formal/verified.json"))
    assert x["fit"]==420 and x["dev"]==140 and x["updates"]==105 and not x["empty"] and not x["truncated"]
    dump(out/"plan.json",dict(route="Official myai.bupt.edu.cn hostname via system resolver, certificate verification on",authorization="Only fourth round, total at most 1000 including failures and retries",
        prior=851,max_extra=149,retries_left=9-before[1],before=before,source=sha(Path(__file__)),mix=sha(mix),outputs=x["outputs"]))
    d=out/TAG
    d.mkdir()
    grade.main(d,[TAG],executor=execute)
    record=d/(TAG+".verified.json")
    assert read(record)["n"]==140 and read(record)["total"]==140
    assert sha(mix)==read(out/"plan.json")["mix"]
    state=dict(path=out.name,receipt=sha(record),after=scope(grade.LEDGER/"calls"),calls=budget(grade.LEDGER/"calls"),mix=sha(mix))
    dump(out/"verified.json",state)
    dump(grade.LEDGER/"final_group.json",state)
if __name__=="__main__":main(Path(sys.argv[1]))
