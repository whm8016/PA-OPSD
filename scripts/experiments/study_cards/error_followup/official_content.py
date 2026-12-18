"""One authorized LongTutor Content evaluation. API retries disabled at every transport boundary."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
import json,os,sys,time,hashlib,subprocess as sp,random,ctypes,threading,shutil,traceback
from direct import BASE,ROOT,read,dump,save,sha
from choices import ORIG
DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parents[3]))
from scripts.experiments.longtutor_reeval.judge_provider import PROVIDERS
from openai import OpenAI
import httpx
bundle=ROOT/"longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle"
sys.path.insert(0,str(bundle/"upstream"))
import compute_ai_tutor_eval_metrics as grader
import openai_helper

def load(p):return json.loads(p.read_text("utf8"))
provider=PROVIDERS["bupt"]
assert __debug__ and provider.model=="deepseek-v4-flash" and provider.url=="https://myai.bupt.edu.cn/llm-gw/v1"
assert sha(Path(grader.__file__))=="44e2106d228f6597a1ab99ff8b4b0fd715026815701d5f1a90341024de808a0a"
assert sha(Path(openai_helper.__file__))=="8e878d8d2e0a7c26f7a9863cbbc3ae7b5416ded55969d2e5a3b1f65f657878ce"
assert sha(bundle/"gold.jsonl")=="9bcc08c3085372c139f58184d79e2d440e9f62220df8ff5393edbf1e39151e50"
manifest=load(bundle/"manifest.json")
assert manifest["upstream_commit"]=="ba40af3b9e976f5960c42a15a645c0e9c3a7d718"
gold={r["_key"]:grader._norm_text(r["content"]) for r in read(bundle/"gold.jsonl")}
assert len(gold)==len(manifest["ids"])==140 and list(gold)==manifest["ids"]
cfg=grader.GradeConfig(provider.model,0,2500,1,False)
local=threading.local()
mu=threading.Lock();pace=threading.Lock();stop=threading.Event()
wake=0.;client=None
def add(f,x):
    with mu,(OUT/f).open("a",encoding="utf8") as fp:
        print(json.dumps(x,ensure_ascii=False),file=fp,flush=True)
def one(slot,a):
    local.row=a;local.slot=slot;local.count=0
    info=dict(slot=slot,id=a["id"],arm=a["arm"])
    try:
        scores,why,err=grader._grade_content_with_gpt(cfg,grader._norm_text(a["content"]),gold[a["id"]])
        assert not err and scores is not None and local.count==int(bool(a["content"].strip()))
        if client is not None:add("scores.jsonl",dict(**info,content_scores=scores,reason=why))
        return scores
    except Exception as ex:
        if client is None:raise
        add("failed.jsonl",dict(**info,failure=type(ex).__name__))
        return None

def create(**kwargs):
    global wake
    a=local.row;slot=local.slot
    local.count+=1
    if local.count!=1:raise RuntimeError("No resends")
    assert kwargs["model"]==provider.model and kwargs["temperature"]==0 and kwargs["max_completion_tokens"]==2500
    system,user=kwargs["messages"]
    assert system["role"]=="system" and system["content"].startswith("You are a strict educational content evaluator.")
    assert user==dict(role="user",content="GOLD:\n"+gold[a["id"]]+"\n\nMODEL:\n"+grader._norm_text(a["content"])+"\n")
    if client is None:
        fixture=dict(history_score=1,strategy_score=2,coherence_score=3,comprehension_score=4,overall_score=5,reason="offline")
        return NS(choices=[NS(message=NS(content=json.dumps(fixture)))])
    assert 1<=slot<=420 and a["id"] in gold
    info=dict(slot=slot,id=a["id"],arm=a["arm"])
    with pace:
        time.sleep(max(0,wake-time.monotonic()))
        if stop.is_set():raise SystemExit("gateway stopped")
        with (OUT/"attempts"/f"{slot:03d}.json").open("x",encoding="utf8") as f:
            json.dump(dict(**info,time=time.time()),f)
        wake=time.monotonic()+5.5
    try:
        kwargs["max_tokens"]=kwargs.pop("max_completion_tokens")
        result=client.chat.completions.create(**kwargs,extra_body={"thinking":{"type":"disabled"}})
    except Exception as exc:
        code=getattr(exc,"status_code",None)
        add("calls.jsonl",dict(**info,status=code,error=type(exc).__name__))
        if code==429:
            with pace:wake=max(wake,time.monotonic()+63)
        if code in (401,403):stop.set()
        raise ValueError("transport") from None
    add("calls.jsonl",dict(**info,status=200,model=result.model,response_id=result.id,
        usage=result.usage.model_dump() if result.usage else None,raw=result.choices[0].message.content if result.choices else None))
    if result.model!=provider.model:
        stop.set();raise SystemExit("model mismatch")
    return result

openai_helper._get_openai_client=lambda *_:NS(chat=NS(completions=NS(create=create)))
def queue(folder):
    d=BASE/folder
    assert folder.startswith("teach_full") and load(d/"status.json")["status"]=="done"
    assert load(d/"verified.json")["pass"] and load(d/"verified.json")["diag"]["n"]==140
    assert load(d/"payload/spec.json")["mode"]=="full"
    assert sha(d/"return.tar")==load(d/"verified.json")["sha"]
    orig=ORIG/"uniform/generate/responses.jsonl"
    assert sha(orig)==load(d/"payload/spec.json")["fixed"]["old"]
    jobs=[];links=[];seen={}
    for i,group in enumerate(zip(read(orig),read(d/"result/dev_ask.jsonl"),read(d/"result/dev_hint.jsonl"),strict=True)):
        ident=manifest["ids"][i]
        link=dict(id=ident,arms={})
        for arm,r in zip(("original","ask","hint"),group):
            assert r["id"]==ident and r["prediction"]==group[0]["prediction"]
            key=ident,grader._norm_text(r["content"])
            if key not in seen:
                jobs.append(dict(id=ident,content=r["content"],arm=arm));seen[key]=len(jobs)
            link["arms"][arm]=seen[key]
        links.append(link)
    assert len(links)==140 and len(jobs)<=420
    return jobs,links

def main(mode,folder):
    global client,OUT
    assert folder.isidentifier() and mode in ("test","prepare","send")
    if mode=="test":
        for j,k in enumerate(gold,1):
            assert list(one(j,dict(id=k,arm="offline",content="离线测试")).values())==[1,2,3,4,5]
        print("140 offline validations. API 0")
        return
    OUT=BASE/"content01"
    jobs,links=queue(folder)
    slots=list(range(1,len(jobs)+1));random.Random(1218).shuffle(slots)
    config=dict(source=folder,sha=sha(BASE/folder/"return.tar"),auth=sha(BASE/"本轮评分约定.md"),
        order=slots,cap=420,unique=len(jobs),retries=0,spacing=5.5,workers=3,model=provider.model,endpoint=provider.url,
        upstream=manifest["upstream_commit"],scorer=sha(Path(grader.__file__)),helper=sha(Path(openai_helper.__file__)),
        gold=sha(bundle/"gold.jsonl"),code=sha(Path(__file__)),thinking="disabled",max_tokens=2500)
    if mode=="prepare":
        assert not OUT.exists()
        dst=Path(os.environ["LOCALAPPDATA"])/"OPSD"/"outputs"/"pa_opsd"/BASE.name/"content01"
        dst.mkdir(parents=True)
        sp.run(["powershell.exe","-NoProfile","-NonInteractive","-Command",
            "$ErrorActionPreference='Stop'; New-Item -ItemType Junction -Path $env:OPSD_LINK -Target $env:OPSD_DEST | Out-Null"],
            env=dict(os.environ,OPSD_LINK=str(OUT.absolute()),OPSD_DEST=str(dst.absolute())),creationflags=sp.CREATE_NO_WINDOW,check=True)
        assert OUT.samefile(dst)
        (OUT/"attempts").mkdir()
        for slot in slots:one(slot,jobs[slot-1])
        dump(OUT/"jobs.jsonl",jobs);dump(OUT/"samples.jsonl",links)
        save(OUT/"config.json",config)
        shutil.copyfile(__file__,OUT/"official_content.py")
        save(OUT/"status.json",dict(status="checked",requests=0))
        print("Frozen",len(jobs),"tasks, zero API")
        return
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    assert load(OUT/"config.json")==config and jobs==read(OUT/"jobs.jsonl") and links==read(OUT/"samples.jsonl")
    original=sp.run
    with patch("subprocess.run",lambda *a,**k:original(*a,**k,creationflags=sp.CREATE_NO_WINDOW)):
        key=provider.key()
    client=OpenAI(api_key=key,base_url=provider.url,max_retries=0,timeout=75,
        http_client=httpx.Client(timeout=75,follow_redirects=False,trust_env=False))
    todo=[v for v in slots if not (OUT/"attempts"/f"{v:03d}.json").exists()]
    save(OUT/"status.json",dict(status="running",pid=os.getpid(),pending=len(todo)))
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            while todo:
                n=1 if len(todo)==len(jobs) else 9
                batch,todo=todo[:n],todo[n:]
                passed=list(pool.map(lambda v:one(v,jobs[v-1]),batch))
                print("remaining",len(todo),"ok",sum(bool(x) for x in passed),len(passed),flush=True)
                if stop.is_set() or not any(passed) and len(batch)>=5:raise RuntimeError("inspect gateway")
        save(OUT/"status.json",dict(status="done",attempts=len(list((OUT/"attempts").glob("*.json")))))
    except BaseException:
        save(OUT/"status.json",dict(status="failed",attempts=len(list((OUT/"attempts").glob("*.json")))))
        raise
    finally:client.close()
if __name__=="__main__":main(*sys.argv[1:])
