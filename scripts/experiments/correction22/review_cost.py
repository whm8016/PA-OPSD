"""Local accounting for critique outcomes. Group exposures can share cached billed responses."""
import sys
from collections import Counter
from . import R,ARMS,sha,read,rows,dump,lines,hidden
from .broker import safe
from .edit import digest

def collect(job):
    v=read(job/"verified.json")
    assert v["fit"]==128 and v["steps"]==32 and not v["smoke"]
    assert v["detail"]==sha(job/"detail.jsonl")
    records=[];windows=[]
    for step in range(1,33):
        d=job/"live"/f"{step:02d}"
        sent=read(d/"sent.json")
        req=read(d/"request.json")
        reply=read(d/"reply.json")
        assert sent["reply"]==sha(d/"reply.json")
        assert sent["request"]==reply["request"]==digest(req)
        assert step==req["step"]
        a=(d/"request.json").stat().st_mtime
        b=(d/"reviews.json").stat().st_mtime
        c=sent["at"]
        # Timestamps belong to the original local Windows filesystem. Copies may change mtimes.
        windows.append(dict(step=step,start=a,reviews=b,sent=c,ok=a<=b<=c,
                     until_reviews=b-a,until_return=c-b,total=c-a))
        for q,f,r in zip(req["queries"],reply["answers"],read(d/"reviews.json"),strict=True):
            assert q["i"]==len(records) and f["binding"]==q["binding"] and f["review"]==r["key"]
            t=dict(i=q["i"],step=step,key=r["key"],status=r["outcome"]["decision"],
              accepted=f["accepted"],claim=r.get("claim"),category=f["category"])
            if t["claim"]:
                p=R/"review"/t["claim"]
                assert sha(p)==r["sha"] and read(p)["key"]==t["key"]
                if r.get("reply"):
                    h=p.with_suffix(".json")
                    assert sha(h)==r["reply"]
                    raw=read(h)
                    choice=raw["choices"][0]
                    u=raw["usage"]
                    assert u["total_tokens"]==u["completion_tokens"]+u["prompt_tokens"]
                    t.update(finish=choice["finish_reason"],empty=not (choice["message"]["content"] or "").strip(),
                      prompt=u["prompt_tokens"],completion=u["completion_tokens"],total=u["total_tokens"])
                    assert choice["finish_reason"]=="stop" or not t["accepted"]
            records.append(t)
    assert len(records)==128 and sum(t["accepted"] for t in records)==v["accepted"]
    for z,t in zip(rows(job/"detail.jsonl"),records,strict=True):
        assert (z["i"],z["category"],z["accepted"])==(t["i"],t["category"],t["accepted"])
    return records,windows

def tokens(records):
    result={}
    for k in ("all","length","stop","accepted","no_response"):
        subset=[z for z in records if k=="all" or k=="accepted" and z["accepted"] or z.get("finish","no_response")==k]
        result[k]=dict(n=len(subset),empty=sum(x.get("empty",False) for x in subset),
                      **{u:sum(x.get(u,0) for x in subset) for u in ("prompt","completion","total")})
    return result

def run(tag,args):
    dest=R/tag;dest.mkdir()
    stats={};all_paths={};events=[];seen={}
    for x in args:
        job=R/x;v=read(job/"verified.json");k=v["key"]
        assert k in ARMS and k not in stats
        data,windows=collect(job)
        for h in data:
            if h["key"] in seen:assert seen[h["key"]]==h
            seen[h["key"]]=h
        assert v["seconds"]==read(job/"result/done.json")["seconds"]
        lines(dest/(k+".jsonl"),data)
        lines(dest/(k+"_time.jsonl"),windows)
        all_paths[x]=sha(job/"verified.json")
        events+=data
        time_fields=("until_reviews","until_return","total")
        time_usable=all(a["ok"] for a in windows) and all(a["sent"]<=b["start"] for a,b in zip(windows,windows[1:]))
        times={s:sum(w[s] for w in windows) for s in time_fields} if time_usable else None
        stats[k]=dict(calls=tokens(data),timing=times,remote_sec=v["seconds"],categories=dict(Counter(t["category"] for t in data)))
    unique=list(seen.values())
    prior=safe()
    accounted=set(x["claim"] for x in unique if x["claim"])
    other=[p for p in (R/"review").glob("*.claim") if p.name not in accounted and read(p)["key"] in seen]
    if set(stats)==set(ARMS):
        assert len(events)==384 and prior["total"]==len(accounted)+len(other)
    total=tokens(unique)
    summary=dict(training=0,api=0,inputs=all_paths,exposure=stats,unique=total,events=len(events),
                 retries_or_other=[q.name for q in other],responses=len(accounted),ledger=prior,
                 files={p.name:sha(p) for p in dest.glob("*.jsonl")})
    dump(dest/"verified.json",summary)
    print(len(events),stats.keys(),total,prior)

if __name__=="__main__":
    hidden()
    tag,*args=sys.argv[1:]
    assert tag.isalnum() and args
    run(tag,args)
