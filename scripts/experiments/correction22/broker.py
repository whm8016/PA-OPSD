"""Local review service. Credentials stay in Windows DPAPI. First request, retry and reuse are distinct."""
import sys,os,time,threading,json,msvcrt,contextlib,datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import httpx
from . import R,SRC,P,PORT,DK,BASE,ARMS,REVIEW_CAP,JUDGE_CAP,hidden,dump,read,rows,sha
from .edit import job,digest,evaluate
from .panel import get_plan
from ..expert21 import MODEL,ENDPOINT,prompt
from ..dk_teacher128.teacher import service,campus_connection
from ..tutor_loss20 import R as PRIOR

CALLS=R/"review"
def info():
    claims=list(CALLS.glob("*.claim"))
    first=len({f.name.split(".")[0] for f in claims})
    return dict(total=len(claims),first=first,retries=len(claims)-first,errors=len(list(CALLS.glob("*.error"))),
                calls_content=len(list((R/"content/calls").glob("*.claim"))))

@contextlib.contextmanager
def exclusive():
    CALLS.mkdir(exist_ok=True)
    with (CALLS/"budget.lock").open("a+b") as f:
        while True:
            try:
                f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);break
            except OSError:time.sleep(.2)
        try:yield
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

def request_key(t):
    return digest(dict(binding=t["binding"],messages=t["messages"],model=MODEL,endpoint=ENDPOINT,temperature=0,max_tokens=6144,thinking="disabled"))

def response(key,task):
    assert key==request_key(task)
    claims=sorted(CALLS.glob(key+".*.claim"))
    if not claims:return None
    p=claims[-1]; c=read(p)
    assert c["key"]==key and c["binding"]==task["binding"] and c["request_sha"]==digest(task["messages"])
    out=dict(claim=p.name,sha=sha(p),key=key)
    f=p.with_suffix(".json")
    if f.exists():
        raw=read(f)
        assert raw["model"]==MODEL and len(raw["choices"])==1
        choice=raw["choices"][0]
        body=choice["message"]["content"] or ""
        if choice["finish_reason"]=="stop":
            outcome=evaluate(task,body)
        else:outcome=dict(decision="length",reason=choice["finish_reason"])
        return dict(**out,reply=sha(f),outcome=outcome,body=body)
    e=p.with_suffix(".error")
    if e.exists():return dict(**out,error=read(e),outcome=dict(decision="gateway"))
    return dict(**out,outcome=dict(decision="unresolved"))

def safe():
    s=info()
    assert s["total"]<=REVIEW_CAP==436 and s["first"]<=396 and s["retries"]<=40
    assert s["calls_content"]<=JUDGE_CAP==480 and s["total"]+s["calls_content"]<=916
    assert not (R/"pause").exists()
    return s

def reserve(t,src):
    k=request_key(t)
    with exclusive():
        current=response(k,t)
        if current and current["outcome"]["decision"]!="gateway":return None
        s=safe()
        now=time.time()
        errs=sorted(CALLS.glob("*.error"),key=lambda x:-x.stat().st_mtime)
        if any(read(e)["status"] in (401,403) for e in errs):raise RuntimeError("authorization unavailable")
        if s["total"]>=REVIEW_CAP or (current and s["retries"]>=40) or (not current and s["first"]>=396):
            return None
        if current and (len(list(CALLS.glob(k+".*.claim")))>=2 or now-read(CALLS/current["claim"])["start"]<40):return None
        if len(errs)>=3 and now-errs[2].stat().st_mtime<120:
            return max(2.,125-(now-errs[2].stat().st_mtime))
        if errs and now-errs[0].stat().st_mtime<30:return 31-(now-errs[0].stat().st_mtime)
        prev=sorted(CALLS.glob("*.claim"),key=lambda p:-p.stat().st_mtime)
        if prev and now-read(prev[0])["start"]<2.45:return max(.25,2.5-(now-read(prev[0])["start"]))
        f=CALLS/(k+(".01.claim" if current else ".00.claim"))
        dump(f,dict(key=k,seq=s["total"]+1,i=t["i"],binding=t["binding"],request_sha=digest(t["messages"]),
             src=src,endpoint=ENDPOINT,model=MODEL,temperature=0,max_tokens=6144,thinking="disabled",start=time.time()))
        return f

def one(client,t,src):
    key=request_key(t)
    while True:
        path=reserve(t,src)
        if not isinstance(path,float):break
        time.sleep(min(path,20))
    if path is not None:
        try:
            result=client.chat.completions.create(model=MODEL,messages=t["messages"],temperature=0,max_tokens=6144,extra_body={"thinking":{"type":"disabled"}})
            assert result.model==MODEL
            dump(path.with_suffix(".json"),result.model_dump(mode="json"))
        except Exception as exc:
            status=getattr(exc,"status_code",None)
            dump(path.with_suffix(".error"),dict(status=status,typ=type(exc).__name__,time=time.time()))
            if status in (401,403) or isinstance(exc,AssertionError):raise RuntimeError("gateway") from None
    r=response(key,t)
    if r is None:raise RuntimeError("limit or missing review")
    if r["outcome"]["decision"]=="unresolved":
        for _ in range(180):
            time.sleep(1);r=response(key,t)
            if r["outcome"]["decision"]!="unresolved":break
    if r["outcome"]["decision"]=="unresolved":raise RuntimeError("unresolved review")
    print(src,t["i"],r["outcome"]["decision"],"cached" if path is None else "new",flush=True)
    return r

class Reviewer:
    def __enter__(self):
        hidden()
        cfg=get_plan()
        assert cfg["review_cap"]==REVIEW_CAP and cfg["judge_cap"]==JUDGE_CAP and cfg["review_retries"]==40
        self.client,g=service()
        assert g.model==MODEL and g.url.rstrip("/")==ENDPOINT and self.client.max_retries==0
        self.cm=campus_connection()
        self.cm.__enter__()
        assert httpx.head("https://myai.bupt.edu.cn/",timeout=18,trust_env=False).status_code==200
        return self
    def __exit__(self,*args):
        self.client.close()
        self.cm.__exit__(*args)
    def review(self,tasks,folder):
        folder.mkdir(parents=True,exist_ok=True)
        src=folder.relative_to(R).as_posix()
        if not (folder/"tasks.json").exists():dump(folder/"tasks.json",tasks)
        assert read(folder/"tasks.json")==tasks
        if not (folder/"reviews.json").exists():
            with ThreadPoolExecutor(max_workers=4) as pool:
                results=list(pool.map(lambda t:one(self.client,t,src),tasks))
            failed=[i for i,r in enumerate(results) if r["outcome"]["decision"]=="gateway"]
            if failed:
                time.sleep(42)
                for i in failed:results[i]=one(self.client,tasks[i],src)
            dump(folder/"reviews.json",results)
        return read(folder/"reviews.json")

def prime(folder):
    """Only an already archived, untouched, deterministic first step. A mismatched live rollout cannot reuse it."""
    p=PRIOR/"b1_fit01"
    ck=read(p/"returned.json")
    assert ck["exit"]==0 and ck["files"]["result/rollouts.jsonl"]==sha(p/"result/rollouts.jsonl")
    assert read(p/"payload/bind.json")["parent"]==BASE
    out=R/folder
    out.mkdir()
    tasks=[]
    for i,(x,w) in enumerate(zip(rows(P/"fit.jsonl")[:4],rows(p/"result/rollouts.jsonl")[:4],strict=True)):
        assert x["id"]==w["id"] and prompt(x["public"])==w["prompt"]
        tasks.append(job(x,w["tokens"],i))
    with Reviewer() as agent:
        result=agent.review(tasks,out)
    dump(out/"verified.json",dict(source=str(p),fit=0,technical=4,issued=safe(),reviews=sha(out/"reviews.json"),tasks=sha(out/"tasks.json")))
if __name__=="__main__":
    assert sys.argv[1]=="prime"
    prime(sys.argv[2])
