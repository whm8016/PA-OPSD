"""Offline paired results. Reject a score if answer, reference or prompt changed."""
import csv,re,sys,numpy as np
from statistics import mean
from ..sft_foundation23.common import *
from ..sft_foundation23.analysis import get_paths,compare,summary
from ..sft_foundation23.grade import FIELDS,deck,budget
from .score import source

def evaluate(out,folder,epochs):
    root=out.parent
    dev=rows(root/"pack02/V4/dev.jsonl")
    refs=gold()
    sc,_=deck.source()
    q=[x["public"][1]["content"].splitlines()[1] for x in dev]
    assert len(dev)==140 and len(set(q))==92
    report={}
    details=[]
    for epoch in epochs:
        tag="e"+str(epoch)
        name="v4_public" if epoch==1 else "v4cycle02"+tag
        clean_score,clean_path=get_paths(name)
        job=root/(tag+"_formal")
        raw_path=source(root,tag) if epoch in (1,4) else job/"result/responses.jsonl"
        assert sha(raw_path)==read(job/"verified.json")["outputs"]
        # Historical E1 and recovered E4 share a request ledger and have separate result directories.
        raw_score=root/("grade01" if epoch==1 else folder)/tag/(tag+".results.jsonl")
        if epoch in (1,4):
            assert sha(raw_score)==read(raw_score.with_suffix("").with_suffix(".verified.json"))["sha"]
        else: raw_score=None
        record={}
        arrays={}
        for arm,path,scores,loss in [
            ("raw",raw_path,raw_score,root/(tag+"_val")),
            ("clean",clean_path,clean_score,R/("v4val01" if epoch==1 else name))]:
            answers=rows(path)
            ratings=rows(scores) if scores else [None]*140
            marks=[]; outside=0; ids=0; times=0
            for i,(x,y,t) in enumerate(zip(dev,answers,ratings,strict=True)):
                assert x["id"]==y["id"] and x["prediction"]==y["prediction"] and x["prompt"]==y["prompt"]
                assert y["content"]==engine().decode(y["tokens"],skip_special_tokens=True)
                assert len(y["tokens"])<=384 and (y["tokens"][-1] in EOS or len(y["tokens"])==384)
                if t:
                    assert t["id"]==y["id"]
                    assert t["pred"]==sc._norm_text(y["content"]) and t["gold"]==sc._norm_text(refs[x["id"]]["content"])
                    assert t["key"]==deck.bind(sc,t["pred"],t["gold"])==t["result"]["key"]
                val=t["result"].get("scores") if t else None
                vec=[val[k] for k in FIELDS+["overall_score"]] if val else [np.nan]*5
                marks.append(vec+[mean(vec[:4])])
                history=json.loads(x["public"][1]["content"].split("学情记录\n")[1].splitlines()[0])["可引用历史"]
                numbers=set(re.findall(r"\[\d+\]",y["content"]))
                missing=numbers-{h.splitlines()[0] for h in history}-{q[i]}
                ids+=bool(numbers);outside+=bool(missing)
                times+=bool(re.search("刚才|刚刚",y["content"]))
                details.append([epoch,arm,i+1,q[i],y["id"],len(y["tokens"]),y["tokens"][-1] in EOS,
                                *marks[-1],",".join(sorted(missing)),y["content"]])
            arrays[arm]=np.asarray(marks,dtype=float)
            v=read(loss/"verified.json")
            if epoch>1:
                jobdir=job if arm=="raw" else R/(name+"_formal")
                assert v["adapter"]==read(jobdir/"verified.json")["adapter"]
                if arm=="clean" and "loss_folder" in v:
                    actual=read(R/v["loss_folder"].removesuffix("_gpu")/"verified.json")
                    assert all(v[k]==actual[k] for k in ("adapter","train","dev","source"))
            assert v["frozen"] and v["train"]["n"]==420 and v["dev"]["n"]==140
            record[arm]=dict(**summary(arrays[arm],answers),bracket=ids,off_card=outside,time_phrase=times,
                             train=v["train"]["loss"],dev=v["dev"]["loss"],sha=sha(path))
        if all(a["graded"]==140 for a in record.values()):
            record["clean_minus_raw"]=compare(arrays["clean"],arrays["raw"],q,np.ones(len(q),dtype=bool))
        report[tag]=record
    with (out/"paired.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["轮次","示范","开发行","题号","ID","词元数","正常停止","历史","策略","连贯","易懂","总评","Content","卡外方括号数字","首答"])
        w.writerows(details)
    dump(out/"verified.json",dict(records=len(details),results=report,ledger=budget(root/"content01/calls"),new_calls=0,script=sha(Path(__file__))))
    print(report)

if __name__=="__main__":evaluate(Path(sys.argv[1]),sys.argv[2],list(map(int,sys.argv[3:])))
