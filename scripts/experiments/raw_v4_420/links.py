"""Offline, high-precision checks of explicit time and outcome claims. Not semantic grading."""
from ..sft_foundation23.common import *
from datetime import datetime
import re,csv,sys
from ..sft_foundation23.analysis import get_paths

def timestamp(row):
    return datetime.fromisoformat(re.search(r"(?m)^时间: (.+)$",row)[1].strip())

def flags(text,public):
    prompt=public[1]["content"]
    cur,card=prompt.split("\n学情记录\n")
    records=json.loads(card.splitlines()[0])["可引用历史"]
    times=[]
    outcomes=[]
    for match in re.finditer(r"(刚刚|刚才)[^，。！？、\[\]\n]{0,13}\[(\d+)\]",text):
        key="["+match[2]+"]"
        q=[t for t in records if t.splitlines()[0]==key]
        if len(q)!=1:continue
        rec=q[0]
        secs=(timestamp(cur)-timestamp(rec)).total_seconds()
        assert secs>=0
        times.append((key,secs))
        stated=re.search(r"(?:做|答)(对|错)",match[0])
        if stated:
            truth=rec.split("结果: ")[-1].strip()
            if truth not in ("正确","错误"):continue
            outcomes.append((key,stated[1],truth,(truth=="正确")!=(stated[1]=="对")))
    return times,outcomes

def main(out,epochs):
    root=out.parent
    dev=rows(root/"pack02/V4/dev.jsonl")
    table=[]
    stats={}
    for e in epochs:
        clean=get_paths("v4_public" if e==1 else f"v4cycle02e{e}")[1]
        folder=root/f"e{e}_formal"
        raw=folder/("result/generate/responses.jsonl" if e==1 else "result/responses.jsonl")
        assert sha(raw)==read(folder/"verified.json")["outputs"]
        for arm,f in [("raw",raw),("clean",clean)]:
            vals=[]
            for i,(x,y) in enumerate(zip(dev,rows(f),strict=True),1):
                assert x["id"]==y["id"] and x["prompt"]==y["prompt"]
                ts,os=flags(y["content"],x["public"])
                vals.append([int(bool(re.search("刚才|刚刚",y["content"]))),int(bool(ts)),int(any(s==0 for _,s in ts)),
                    int(any(s>=3600 for _,s in ts)),int(any(s>=86400 for _,s in ts)),int(bool(os)),int(any(z[-1] for z in os))])
                table.append([e,arm,i,repr(ts),repr(os),y["content"],x["public"][1]["content"]])
            assert len(vals)==140
            stats[f"{e}_{arm}"]=dict(zip(("phrase","unique","same_second","ge_hour","ge_day","explicit_result","opposite"),map(sum,zip(*vals))))
    with (out/"links.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["轮次","组别","行号","旧题及间隔秒","明确正误及相反标记","首答","模型可见内容"])
        w.writerows(table)
    dump(out/"verified.json",dict(epochs=epochs,script=sha(Path(__file__)),rows=len(table),stats=stats,api=0))
    print(stats)
if __name__=="__main__":main(Path(sys.argv[1]),list(map(int,sys.argv[2:])))
