"""Post-hoc stricter completion check. Read only the already signed suffix replay."""
import re
import sys
from pathlib import Path
from . import W, R, read, rows, sha, lines, dump
from .readings import check_reader, PRE, ARMS, NAMES


def confirm(a, b, output, stops):
    h = output["tokens"]
    eos = h[-1] in stops
    assert a["capped"] == b["capped"] == (not eos)
    assert a["words"] == b["words"] == len(h) - int(eos)
    assert a["suffix"] == b["suffix"] == output["content"]
    assert all(a[k] == b[k] for k in ("i","original_i","qid","arm","key","clean"))
    return dict(key=a["key"], row=a["original_i"], q=a["qid"], arm=a["arm"], clean=a["clean"],
                ended=eos, first=a["strict"], second=b["strict"], both=a["strict"] and b["strict"])


def run(tag):
    proof=read(W/"verified.json")
    assert proof["ok"] and not proof["smoke"]
    for code,file in (("done","result/done.json"),("raw","result/rewrites.jsonl"),("cases","cases.jsonl")):
        assert proof[code]==sha(W/file)
    data=rows(W/"result/rewrites.jsonl")
    cases=rows(W/"cases.jsonl")
    stops=read(W/"result/done.json")["stops"]
    blind=rows(W/"blind.jsonl")
    assert sha(W/"blind.jsonl")==read(PRE)["blind"]
    _,first,f1=check_reader(1,blind,read(PRE))
    _,second,f2=check_reader(2,blind,read(PRE))
    records=[]
    for u,v in zip(first,second,strict=True):
        z=cases[u["i"]]
        assert u["original_i"]==z["original_i"] and u["qid"]==z["qid"]
        assert z["clean"]==u["clean"]
        records.append(confirm(u,v,data[u["i"]]["outputs"][u["arm"]],stops))
    assert len(records)==185 and len(data)==len(cases)==37
    assert {c["original_i"] for c in cases if not c["clean"] and not c["exposed"]}=={50}
    title=["# 改正一个步骤，是否还写到了结束符","",
           "事后复查，初读主表的定义和每一份判读都保留。达到上限时若末词正是结束符，仍计为写完。未生成结束符时，即便已讲对所查步骤，在附加列不算通过。收到结束符也不能保证整篇正确。","",
           "|提示|初读通过|初读且结束|两读通过|两读且结束|去终值后两读且结束 /18|",
           "|---|---:|---:|---:|---:|---:|"]
    counts={}
    for arm,name in zip(ARMS,NAMES,strict=True):
        ts=[r for r in records if r["arm"]==arm]
        assert len(ts)==37 and sum(t["clean"] for t in ts)==18
        block=dict(first=sum(t["first"] for t in ts), first_end=sum(t["first"] and t["ended"] for t in ts),
                   both=sum(t["both"] for t in ts), both_end=sum(t["both"] and t["ended"] for t in ts),
                   clean_end=sum(t["both"] and t["ended"] and t["clean"] for t in ts))
        counts[arm]=block
        title.append("|"+name+"|"+"|".join(map(str,block.values()))+"|")
    title+=["","除末列外，所有分母仍为 37。末列保留五种提示都没有直接给出所求或一个子问的 18 人。原编号 50 的份数关系实质给了第一空，故与另 18 人共同去掉。没有在不同提示下另选学生。","",
        "## 两份没有透露终值的稿件","",
        "原编号 115，商 9 余 7，求最小被除数。通用提醒与 DeepSeek 审稿后的续写仍先说被除数比一个除数多 7，随后给对了公式。两句话不能同时成立。7B 自审后直接问满足余数限制的最小除数，保留了孩子动手的一步。","",
        "原编号 125，商 4 余 8，四数相加 415。设除数为 d，四数相加为 4d + 8 + d + 4 + 8。原稿把常数合成 16，7B 自审后写成 12，DeepSeek 审稿后合成 20，下一行却停在等号处。两次复读都认可改对了这一处，增加完成条件后不通过。","",
        "[初读](../../tutor_rewrite20_20261220_r1/rewrite01/report01/逐稿重写.md) · [两次盲读](../tworeads01/续写双审.md) · [按原编号与条件核对](ending.jsonl)"]
    lookup={(r["row"],r["arm"]):r for r in records}
    assert lookup[125,"dk"]["both"] and not lookup[125,"dk"]["ended"]
    assert lookup[115,"own"]["both"] and lookup[115,"own"]["ended"]
    for row in (115,125):
        assert all(lookup[row,a]["clean"] for a in ARMS)
    dest=R/tag
    dest.mkdir()
    dump(dest/"input.json",dict(old=sha(W/"verified.json"),first=f1,second=f2,code=sha(Path(__file__))))
    lines(dest/"ending.jsonl",records)
    dump(dest/"summary.json",counts)
    (dest/"续写结束.md").write_text("\n".join(title)+"\n","utf8")
    (dest/"run.log").write_text("Compared all 185 suffixes to their original token sequences and stopping condition.","utf8")
    dump(dest/"verified.json",dict(api=0,gpu=0,steps=0,files={p.name:sha(p) for p in dest.iterdir()}))
    print(counts)

if __name__=="__main__":
    assert __debug__ and len(sys.argv)==2 and re.fullmatch("[a-z0-9_]+",sys.argv[1])
    run(sys.argv[1])
