"""Audit literal outcome supervision and teacher-forced CE. Keep separate from free-answer claims."""
from collections import Counter
from statistics import mean
import csv,sys
from .common import *
from .outcome_flags import POS,NEG

def role(arm,i,kind,text,m):
    if kind=="negative" and (i in (324,341,366) if arm=="V4" else i==19):
        assert "这道" in text[:m.start()] or "这次" in text[:m.start()]
        return "current"
    if kind=="positive" and "一定可以" in text[max(0,m.start()-6):m.start()]:
        assert arm=="V4" and i in (89,361)
        return "encouragement"
    return kind

def audit(out,arm,names,selected):
    path=dataset(arm)/"train.jsonl"
    data=rows(path)
    ev=rows(R/"exposure01"/(arm+".jsonl"))
    assert len(ev)==len(data)==(420 if arm=="V4" else 128)
    metadata=read(R/"exposure01/verified.json")
    assert metadata["stats"][arm]["sha"]==sha(path)
    tok=engine()
    groups={}
    for name in names:
        v=read(R/name/"verified.json")
        if name=="v4val01":folder=name+"_full_gpu"
        elif name=="mix01_initial":folder="mix01_initial_gpu"
        else:folder=v.get("loss_folder",name+"_val_gpu")
        loss=R/folder/"result/loss.jsonl"
        assert v["frozen"] and v["receipt"]["updates"]==0 and v["source"]==sha(loss)
        groups[name]=[f for f in rows(loss) if f["split"]=="train"]
        assert len(groups[name])==len(data)
    records=[]
    for i,(r,z) in enumerate(zip(data,ev,strict=True),1):
        text=r["content"]
        assert r["id"]==z["id"]
        label=z["selected"]
        history=json.loads(r["public"][1]["content"].split("学情记录\n")[1].splitlines()[0])["可引用历史"]
        if arm=="M" and i==3:
            # Both facts are visible. The original evidence list identified only the negative attempt.
            plus=next(h for h in history if h.startswith("[3813]"))
            minus=next(h for h in history if h.startswith("[3816]"))
            assert plus.endswith("正确") and minus.endswith("错误")
            assert "另一道加法题" in text and "被减数末尾多写一个0" in text
        enc=tok.encode(text,add_special_tokens=False)
        assert enc.ids+[151645]==r["target"]
        spans=[]
        for pattern,kind in [(POS,"positive"),(NEG,"negative")]:
            for m in pattern.finditer(text):
                category=role(arm,i,kind,text,m)
                idx=[j for j,(a,b) in enumerate(enc.offsets) if a<m.end() and b>m.start()]
                assert idx and idx[-1]<len(r["target"])-1
                if category=="positive":assert z["right"]>0
                if category=="negative":assert z["wrong"]>0
                spans.append(dict(group=category,span=m.span(),phrase=m.group(),context=text[max(0,m.start()-22):m.end()+12],
                                  target_index=idx,logit_index=[len(r["prompt"])-1+j for j in idx]))
        scores={}
        for name,source in groups.items():
            u=source[i-1]
            assert u["id"]==z["id"] and u["tokens"]==len(r["target"])
            scores[name]={}
            for kind in ("positive","negative","current","encouragement"):
                idx=sorted({j for q in spans if q["group"]==kind for j in q["target_index"]})
                if idx:scores[name][kind]=dict(tokens=len(idx),ce=mean(u["position_ce"][j] for j in idx))
        records.append(dict(arm=arm,i=i,key=z["id"],panel=z["id"] in selected,evidence=label,
                      text=text,spans=spans,frozen=scores,card=z["candidate"],n=len(r["target"])))
    save(out/(arm+".jsonl"),records)
    stats={}
    for panel in ("all","matched"):
        subset=[r for r in records if r["panel"] or panel=="all"]
        assert len(subset)==(len(data) if panel=="all" else 128)
        signals={}
        for k in ("positive","negative","current","encouragement"):
            have=[r for r in subset if any(j["group"]==k for j in r["spans"])]
            signals[k]=dict(n=len(have),hits=sum(sum(j["group"]==k for j in r["spans"]) for r in have),
                tokens=sum(r["frozen"][names[0]][k]["tokens"] for r in have),evidence=Counter(r["evidence"] for r in have),
                mean_ce={name:mean(r["frozen"][name][k]["ce"] for r in have) if have else None for name in names})
        stats[panel]=dict(size=len(subset),signals=signals,targets=sum(r["n"] for r in subset),
             can_reference_wrong=sum(r["card"] in ("incorrect","both") for r in subset),
             marked_wrong_reference=sum(r["evidence"] in ("incorrect","both") for r in subset))
        print(arm,panel,stats[panel]["can_reference_wrong"],stats[panel]["marked_wrong_reference"],
                    [(k,z["n"],z["tokens"]) for k,z in signals.items()],flush=True)
    return records,stats

def main(out):
    ids={s["id"] for s in rows(dataset("M")/"train.jsonl")}
    assert len(ids)==128
    all_rows=[]
    groups={}
    for arm,names in [("V4",read(R/"v4cycle02/verified.json")["complete"]),("M",["mix01_initial","mix01"])]:
        records,stats=audit(out,arm,names,ids)
        groups[arm]=stats;all_rows+=records
    assert {r["key"] for r in all_rows if r["arm"]=="V4" and r["panel"]}==ids
    with (out/"positions.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["组别","序号","在128中","已标引证","位置类别","原词","上下文","监督目标位置（从0起）","预测位置（从0起）"])
        for r in all_rows:
            for y in r["spans"]:
                w.writerow([r["arm"],r["i"],r["panel"],r["evidence"],y["group"],y["phrase"],y["context"],y["target_index"],y["logit_index"]])
    dump(out/"verified.json",dict(summary=groups,code=sha(Path(__file__)),v4=sha(out/"V4.jsonl"),mixed=sha(out/"M.jsonl"),
         patterns=[POS.pattern,NEG.pattern],api=0,scope="Post-hoc exact phrase hits only. Offset-overlapping target tokens. No inference about all paraphrases."))
if __name__=="__main__":main(Path(sys.argv[1]))
