"""Re-parse the two endpoint comparisons from original DeepSeek returns, offline."""
import sys
from collections import Counter
from ..sft_foundation23.common import *
from ..sft_foundation23.grade import deck,budget,token,LEDGER
from ..sft_foundation23.analysis import get_paths
from ..harness_forward140.reparse import parse
def main(out,fourth):
    root=out.parent
    current=root/"content01"
    cfg=read(current/"config.json")
    assert cfg["commit"]==deck.UPSTREAM=="ba40af3b9e976f5960c42a15a645c0e9c3a7d718"
    assert cfg["model"]==deck.MODEL=="deepseek-v4-flash" and cfg["url"]=="https://myai.bupt.edu.cn/llm-gw/v1"
    for folder in [LEDGER,V/"score01",O/"nightGrade01"]:
        clean=read(folder/"config.json")
        assert all(clean[k]==cfg[k] for k in ["commit","model","url","temperature","max_tokens","gold","sha","helper"])
    sc,refs=deck.source()
    gold={x["_key"]:sc._norm_text(x["content"]) for x in refs}
    cache={};checked=[];valid=Counter()
    for arm,path in [("raw1",root/"grade01/e1/e1.results.jsonl"),("raw4",root/fourth/"e4/e4.results.jsonl"),
                     ("clean1",get_paths("v4_public")[0]),("clean4",get_paths("v4cycle02e4")[0])]:
        rec=rows(path)
        assert len(rec)==140 and {x["id"] for x in rec}==set(gold)
        for x in rec:
            assert x["gold"]==gold[x["id"]]
            name=x["result"]["slot"].rsplit("_",1)[0]
            folder={"v4":V/"score01","A":O/"nightGrade01"}.get(name,current if arm.startswith("raw") else LEDGER)
            result=parse(sc,x,cache,folder)
            if result:valid[arm]+=1
            checked.append(dict(arm=arm,id=x["id"],key=x["key"],source=result))
    save(out/"checked.jsonl",checked)
    c=current/"calls"
    counts=Counter()
    for f in c.glob("*.claim"):
        v=read(f.with_suffix(".score"))
        assert read(f)["key"]==v["key"]
        counts["valid" if v["scores"] else "transport" if f.with_suffix(".error").exists() else "parse"]+=1
    attempts,retries=budget(c)
    assert attempts<=300 and retries<=20 and sum(counts.values())==attempts
    report=dict(valid=valid,records=len(checked),unique=len(cache),attempts=attempts,retries=retries,counts=counts,
        usage=token(c),calls_added=0,source=sha(Path(__file__)),checked=sha(out/"checked.jsonl"))
    dump(out/"verified.json",report)
    print(report)
if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2])
