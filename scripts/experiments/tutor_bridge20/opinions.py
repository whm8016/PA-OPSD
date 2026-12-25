"""Post-hoc join of the original review text and two readings of actual suffixes."""
from pathlib import Path
import re
import sys
from . import R, W, read, rows, lines, dump, sha
from .readings import check_reader, PRE


def quoted(note, phrase):
    action, quote, advice = note.split("｜", 2)
    assert action=="修改" and quote.strip() and advice.strip() and phrase.strip()
    return phrase in quote


def counts(data):
    good=[r for r in data if r["review_ok"]]
    literal=[r for r in good if r["literal"]]
    ok=[r for r in data if r["repair_ok"]]
    return dict(total=len(data),review=len(good),repair=len(ok),
                first=sum(x["first"] for x in data),second=sum(x["second"] for x in data),
                double=sum(x["repair_ok"] for x in good),
                other=sum(not x["review_ok"] for x in ok),
                exact=len(literal),exact_ok=sum(x["repair_ok"] for x in literal),
                exact_ended=sum(x["repair_ok"] and x["ended"] for x in literal))


def build(tag):
    q=R/"opinionpaired01"
    e=R/"ending01"
    for p in (q,e):
        proof=read(p/"verified.json")
        assert not proof["api"] and not proof["gpu"] and all(sha(p/f)==h for f,h in proof["files"].items())
    assert sha(W/"cases.jsonl")==read(W/"verified.json")["cases"]
    pool=rows(q/"people.jsonl")
    all_cases=rows(W/"cases.jsonl")
    assert len(pool)==len({x["i"] for x in pool})==63 and len(all_cases)==37
    blind=rows(W/"blind.jsonl")
    _,a,f1=check_reader(1,blind,read(PRE))
    _,b,f2=check_reader(2,blind,read(PRE))
    v=read(e/"input.json")
    assert v["first"]==f1 and v["second"]==f2
    by={x["i"]:x for x in pool}
    slots={(x["original_i"],x["arm"]):(x,y,z) for x,y,z in zip(a,b,rows(e/"ending.jsonl"),strict=True)}
    assert len(slots)==185
    data=[]
    for c in all_cases:
        i=c["original_i"]
        assert (i in by)==(c["own"] and c["dk"])
        if i not in by: continue
        row=by[i]
        assert row["id"]==c["id"] and row["qid"]==c["qid"]
        for k in ("own","dk"):
            note=row[k]
            assert note["review"]==c["comments"][k]
            assert note["both"]==(note["first"]==note["second"]=="V")
            x,y,z=slots[i,k]
            assert x["key"]==y["key"]==z["key"] and x["suffix"]==y["suffix"]
            assert x["active"] and x["both"] and z["both"]==(x["strict"] and y["strict"])
            assert z["row"]==i and z["arm"]==k and z["ended"]==(not x["capped"])
            data.append(dict(index=i,arm=k,qid=c["qid"],issue=c["anchor"]["phrase"],
                             literal=quoted(note["review"],c["anchor"]["phrase"]),note=note,review_ok=note["both"],
                             answer=x["suffix"], first=x["strict"],second=y["strict"],repair_ok=z["both"],
                             why=[x["reason"],y["reason"]],ended=z["ended"],clean=x["clean"]))
    assert len(data)==56
    tables={}
    for name,valid in [("paired",data),("no_direct_hint",[t for t in data if t["clean"]])]:
        tables[name]={arm:counts([t for t in valid if t["arm"]==arm]) for arm in ("own","dk")}
    assert [tables["paired"][k]["review"] for k in ("own","dk")]==[1,21]
    title=["# 审稿意见说对了，导师就一定能改对吗","",
           "看过两张结果表后追加的核查，不改变原先两份判断。先前[两次阅读修改意见](../修改意见双审.md)有 63 份同时具备两种可定位审稿。另有[37 份已定位数学错稿](../tworeads01/续写双审.md)真的重写过。二者同人、同题、意见逐字相同的共有 28 份。没有缺意见时的回退。","",
           "意见通过要求两次都认定它提出了真实问题且改法有依据。续写通过要求两次都认定它修正了预定数学错、能推进且没有新错、回避、缺漏和直答。意见可能在讲另一件事。","",
           "|同稿范围|来源|人数|意见通过|续写初读通过|续写复读通过|续写两次通过|意见和续写都通过|","|---|---|---:|---:|---:|---:|---:|---:|"]
    for name,text in (("paired","共同可比"),("no_direct_hint","再去答案提示")):
        for k,label in (("own","7B 自审"),("dk","DeepSeek")):
            t=tables[name][k]
            title.append("|"+text+"|"+label+"|"+"|".join(str(t[f]) for f in ("total","review","first","second","repair","double"))+"|")
    d=tables["paired"]["dk"]
    title+=["","在相同的 28 份里，DeepSeek 审稿中有 21 份两次都被认可，只有 7 份也出现了两次都通过的续写。7B 自审中有 7 份意见没有得到两次认可，续写却两次都过。这并不能证明给错提示有帮助。重写切口改变、原文线索和别的正确内容也可能影响续写。","",
        f"用一个更窄的文字核对，在 21 份认可的外审中，有 {d['exact']} 份引文逐字包含预先定位的整个错片段，{d['exact_ok']} 份随后两次都通过，{d['exact_ended']} 份同时生成了结束符。仅匹配引文字段，改写、标点或省略都可能使匹配失败。没有把其余意见一概判成跑题。","",
        "|原编号|实际发生的事|说明|","|---:|---|---|",
        "|11|外审正确指出原来 [4144] 的记录是错，不能表扬。预先要修的是等腰三角形两个底角的和还没平分。|找到了真问题，两次核对的目标不同。|",
        "|115|商 9 余 7。外审写了应比除数的 9 倍多 7，续写仍先说比一个除数多 7。自审把原来正确的反问当作错处，但重写改问除数最小是多少。|建议正确也可能未被采用，反过来也可能发生。|",
        "|125|四数之和为 415。外审将常数 16 改为 20。续写合对了常数，下一行却停在等号。|局部修正和完整讲解仍有差距。|","",
        "下一次让程序先验算被指出的等式，再要求意见对准待改的那一步。核对整段新回答之后，另测撤掉意见的学生。先不要把外审质量的差距当成部署效果。","",
        "[逐条意见、续写和四份理由](pairs.jsonl) · [切换同一份稿的提示](../revision01/错稿怎么改.html) · [统计](summary.json)"]
    folder=R/tag
    folder.mkdir()
    files=[W/"verified.json",W/"score01/verified.json",W/"score02/verified.json",q/"verified.json",e/"verified.json",Path(__file__)]
    dump(folder/"input.json",{str(f):sha(f) for f in files})
    lines(folder/"pairs.jsonl",data)
    dump(folder/"summary.json",tables)
    (folder/"意见与续写.md").write_text("\n".join(title)+"\n","utf8")
    (folder/"run.log").write_text("Compared 28 pairs of original opinions and rewrites. Exact text, same student, same problem. Descriptive only.","utf8")
    dump(folder/"verified.json",dict(steps=0,api=0,gpu=0,files={f.name:sha(f) for f in folder.iterdir()}))
    print(tables)

if __name__=="__main__":
    assert __debug__ and len(sys.argv)==2 and re.fullmatch("[a-z0-9_]+",sys.argv[1])
    build(sys.argv[1])
