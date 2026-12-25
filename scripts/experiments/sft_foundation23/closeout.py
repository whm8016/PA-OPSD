"""Verify per-attempt authorization, exported weights and actual replay. Read-only, no network."""
import sys,csv,zipfile
from collections import Counter,defaultdict
from .common import *

def verify(out,check):
    proof=read(check/"verified.json")
    c=R/"content01/calls"
    final=read(c.parent/"final_group.json")
    logs=defaultdict(Counter)
    calls=[];slots={};success=set()
    for f in c.glob("*.claim"):
        job=read(f)
        slot=job["slot"]
        tag=slot.rsplit("_",1)[0]
        seq=job["seq"]
        if not 1<=seq<=1000 or (seq>851)!=(tag=="v4cycle02e4"):
            raise ValueError("Unexpected grading task")
        score=read(f.with_suffix(".score"))
        assert job["key"]==score["key"]==slots.setdefault(slot,job["key"])
        assert job["slot"]==score["slot"]
        err=f.with_suffix(".error")
        raw=f.with_suffix(".json")
        if score.get("scores"):
            assert raw.is_file() and not err.exists() and slot not in success
            assert set(score["scores"])=={"history_score","strategy_score","coherence_score","comprehension_score","overall_score"}
            success.add(slot)
            status="valid"
        elif err.is_file():status=read(err)["error"]
        else:status="parser"
        counter=logs[tag]
        counter["all"]+=1
        counter[status]+=1
        counter["retries"]+=int(f.stem.split(".")[-1])>0
        calls.append((seq,tag,f.stem,status,sha(f),sha(f.with_suffix(".score")),sha(raw) if raw.exists() else ""))
    calls.sort()
    assert [t[0] for t in calls]==list(range(1,len(calls)+1))
    assert len(calls)==proof["total"]==final["after"][0] and len(calls)<=1000
    assert sum(q["retries"] for q in logs.values())==proof["retries"]
    assert len(success)==proof["new"] and len(slots)==len(success)+proof["missing"]
    assert logs["mix01"]["all"]==164 and logs["mix01"]["valid"]==12
    assert logs["v4cycle02e4"]["valid"]==140 and logs["v4cycle02e4"]["all"]<=149
    assert final["mix"]==sha(R/"grade04/mix01/mix01.results.jsonl")
    assert proof["population"]==1680 and proof["missing"]==128
    with (out/"ledger.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["流水号","组别","请求","状态","登记摘要","评分摘要","原文摘要"])
        w.writerows(calls)
    items={}
    for package,replay in [("release02","replay03"),("candidateV2","replayV2"),("candidateV4","replayV4")]:
        stamp=read(R/package/"verified.json")
        trace=read(R/replay/"verified.json")
        path=R/package/(stamp["name"]+".zip")
        assert stamp["zip"]==sha(path)
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            assert all(".." not in Path(n).parts and not Path(n).is_absolute() for n in z.namelist())
        assert trace["complete"]==trace["n"]==140
        assert trace["protocol"]==stamp["protocol"]["protocol"]
        assert trace["adapter"]==sha(R/package/stamp["name"]/"adapter/adapter_model.safetensors")
        items[stamp["name"]]=dict(zip=sha(path),adapter=trace["adapter"],protocol=trace["protocol"],total=trace["n"])
    assert len({v["protocol"] for v in items.values()})==1
    tested=read(R/"writerV01/verified.json")
    assert tested["exact"]==tested["count"]==4 and tested["adapter"]==V4_SHA
    assert tested["protocol"]==items["SFT420-V4-E1"]["protocol"]
    assert sha(R/"grade04/mix01/mix01.results.jsonl")==final["mix"]
    statuses={}
    for name in ["idle21592_01","idle21647_01"]:
        idle=read(R/name/"status.json")
        shown=read(R/name/"visible.json")
        assert idle["idle"] and shown["visible"] and len(idle["logs"])==2
        statuses[name]=dict(last=idle["logs"][-1]["at"],visible=shown["seen_at"],released="unconfirmed")
    dump(out/"verified.json",dict(parent=sha(check/"verified.json"),logs=logs,items=items,devices=statuses,
           total=len(calls),after=logs["v4cycle02e4"]["all"],valid=len(success),retries=proof["retries"],
           index=sha(out/"ledger.csv"),additional=0,script=sha(Path(__file__))))
if __name__=="__main__":verify(Path(sys.argv[1]),R/sys.argv[2])
