"""One append-only API ledger. Reuse only identical official requests. Never submit incomplete rosters."""
import sys,ctypes
from collections import Counter
from statistics import mean
from ..dk_teacher128.grade import execute,last,budget,deck
from .common import *

LEDGER=R/"content01"
FIELDS=["history_score","strategy_score","coherence_score","comprehension_score"]
CAP=1000

def source(tag):
    if tag in {"v4_public","v4_oracle","a_public","a_oracle"}:
        v,arm=tag.split("_")
        d=R/(v+"read01")
        assert sha(d/(arm+".jsonl"))==read(d/"verified.json")[arm]
        return d/(arm+".jsonl")
    job=R/(tag+"_formal")
    path=job/"result/responses.jsonl"
    assert sha(path)==read(job/"verified.json")["outputs"]
    return path

def token(d):
    u=Counter()
    for p in d.glob("*.json"):
        res=read(p)
        assert res["model"]=="deepseek-v4-flash"
        u.update({k:v for k,v in (res.get("usage") or {}).items() if type(v)==int})
    return u

def main(out,tags,executor=execute):
    if (LEDGER/"final_group.json").exists():
        raise RuntimeError("This SFT grading run is closed. Use analysis or recheck for offline replay.")
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    LEDGER.mkdir(exist_ok=True)
    c=LEDGER/"calls"
    signed={}
    for tag in tags:
        src=source(tag)
        signed[tag]=dict(input=src.as_posix(),sha=sha(src))
    dump(out/"source.json",dict(inputs=signed,entry=sha(Path(__file__)),previous=budget(c)))
    def batches(sc,refs):
        cache={}
        cfg=read(LEDGER/"config.json")
        assert cfg["model"]=="deepseek-v4-flash" and cfg["url"]=="https://myai.bupt.edu.cn/llm-gw/v1"
        gold={z["_key"]:z for z in refs}
        assert len(gold)==140
        for source_file in [V/"score01/results.jsonl",O/"nightGrade01/A.results.jsonl"]:
            base=read(source_file.parent/"config.json")
            assert all(base[k]==v for k,v in cfg.items() if k not in ("authorized","extra_cap"))
            for x in rows(source_file):
                assert x["key"]==x["result"]["key"]==deck.bind(sc,x["pred"],x["gold"])
                assert x["gold"]==sc._norm_text(gold[x["id"]]["content"])
                if x["result"].get("scores"):
                    cache[x["key"]]=x["result"]
        for path in sorted(c.glob("*.score")):
            x=read(path)
            if x.get("scores") and x.get("key"):
                cache[x["key"]]=x
        for tag in tags:
            vals=rows(source(tag))
            assert len(vals)==140 and {x["id"] for x in vals}==set(gold)
            jobs=[];pending={}
            for i,x in enumerate(vals):
                pred=sc._norm_text(x["content"])
                ref=sc._norm_text(gold[x["id"]]["content"])
                key=deck.bind(sc,pred,ref)
                assert key
                j=dict(id=x["id"],pred=pred,gold=ref,key=key,slot=f"{tag}_{i:03}")
                jobs.append(j)
                if key not in cache:
                    pending.setdefault(key,j)
            save(out/(tag+".jobs.jsonl"),jobs)
            print(tag,"new",len(pending),"prev",budget(c),flush=True)
            if budget(c)[0]+len(pending)>CAP:
                raise RuntimeError("Insufficient remaining task budget")
            yield tag,list(pending.values())
            results=[]
            for j in jobs:
                k=j["key"]
                rec=cache.get(k) or last(pending[k],c)
                assert not rec or rec["key"]==k
                results.append(dict(**j,result=rec,reused=k not in pending))
                if rec.get("scores"):
                    cache[k]=rec
            save(out/(tag+".results.jsonl"),results)
            s=[r["result"]["scores"] for r in results if r["result"].get("scores")]
            report=dict(tag=tag,total=140,n=len(s),calls=budget(c),reused=sum(j["reused"] for j in results),
                        mean=mean(mean(x[k] for k in FIELDS) for x in s) if len(s)==140 else None,
                        means={k:mean(x[k] for x in s) for k in FIELDS+["overall_score"]} if len(s)==140 else {},
                        sha=sha(out/(tag+".results.jsonl")))
            dump(out/(tag+".verified.json"),report)
            print(report,flush=True)
    executor(LEDGER,CAP,35,batches)
    dump(out/"verified.json",dict(tags=tags,calls=budget(c),usage=token(c)))
if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2:])
