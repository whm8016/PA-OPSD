"""Offline, replay the original LongTutor content parser for every distinct judge request."""
from .common import *
from .analysis import get_paths
from .grade import LEDGER,budget,token,deck
from ..harness_forward140.reparse import parse
from collections import Counter
import sys
def run(out,report):
    summary=read(report/"summary.json")
    sc,refs=deck.source()
    raw_gold={x["_key"]:sc._norm_text(x["content"]) for x in refs}
    cfg=read(LEDGER/"config.json")
    assert cfg["commit"]==deck.UPSTREAM=="ba40af3b9e976f5960c42a15a645c0e9c3a7d718"
    assert cfg["model"]==deck.MODEL=="deepseek-v4-flash"
    assert cfg["url"]=="https://myai.bupt.edu.cn/llm-gw/v1"
    origins={"v4":V/"score01","A":O/"nightGrade01"}
    for f in origins.values():
        old=read(f/"config.json")
        assert all(old[k]==cfg[k] for k in ["commit","model","url","temperature","max_tokens","gold","sha","helper"])
    index={};counts={};record=[]
    for tag,stats in summary["runs"].items():
        p,f=get_paths(tag)
        assert stats["source"]==sha(f) and stats["scores"]==sha(p)
        valid=Counter()
        students=set()
        for x,y in zip(rows(p),rows(f),strict=True):
            k=y["id"]
            assert k==x["id"] and sc._norm_text(y["content"])==x["pred"] and x["gold"]==raw_gold[k]
            assert x["key"]==deck.bind(sc,x["pred"],x["gold"])
            slot=x["result"]["slot"].rsplit("_",1)[0]
            folder=origins.get(slot,LEDGER)
            node=parse(sc,x,index,folder)
            if node is None:
                assert tag in ("mix01","v4cycle02e4") and x["result"]["scores"] is None
                assert folder==LEDGER and k not in students
                docs=sorted((folder/"calls").glob(x["result"]["slot"]+".*.score"))
                assert read(docs[-1])==x["result"] and x["key"]==read(docs[-1].with_suffix(".claim"))["key"]
                students.add(k)
                record.append(dict(group=tag,id=k,request=x["key"],scores=None,error=x["result"].get("error"),ledger=docs[-1].as_posix()))
                continue
            assert node["scores"]==x["result"]["scores"] and sha(Path(node["raw"]))==node["sha"]
            assert Path(node["raw"]).parent==folder/"calls"
            valid[folder.name]+=1
            students.add(k)
            record.append(dict(group=tag,id=k,request=x["key"],**node))
        assert sum(valid.values())==stats["graded"] and len(students)==140
        counts[tag]=valid
        print(tag,dict(valid),len(index),flush=True)
    save(out/"records.jsonl",record)
    attempts,retries=budget(LEDGER/"calls")
    ledger=Counter()
    new_in_use={Path(x["raw"]).stem for x in index.values() if Path(x["raw"]).parent==LEDGER/"calls"}
    for claim in (LEDGER/"calls").glob("*.claim"):
        score=claim.with_suffix(".score")
        if not score.exists():
            ledger["pending"]+=1
            continue
        v=read(score)
        assert v["key"]==read(claim)["key"] and v["slot"]==read(claim)["slot"]
        if v.get("scores"):
            ledger["scored"]+=1
            assert claim.stem in new_in_use
        elif claim.with_suffix(".error").exists():
            ledger["transport_error"]+=1
        else:
            ledger["parse_error"]+=1
    assert sum(ledger.values())==attempts==summary["calls"] and retries==summary["retries"]
    assert ledger.get("pending",0)==0 and ledger["scored"]==len(new_in_use)
    failed=sum(x.get("scores") is None for x in record)
    assert ledger["scored"]+retries+failed==attempts and attempts<=1000 and retries<=44
    assert len(record)==140*len(summary["runs"])
    dump(out/"verified.json",dict(records=sha(out/"records.jsonl"),config=cfg,counts=counts,valid=len(record)-failed,
           population=len(record),missing=failed,
           unique=len(index),new=len(new_in_use),total=attempts,retries=retries,stats=ledger,
           usage=token(LEDGER/"calls"),additional=0,parser=sha(Path(sys.modules[parse.__module__].__file__))))
if __name__=="__main__":run(Path(sys.argv[1]),R/sys.argv[2])
