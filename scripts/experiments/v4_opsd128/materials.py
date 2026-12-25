"""Build the B-E views using only audited V4 events and same-case validated math."""
import json,sys,shutil
from datetime import datetime
from pathlib import Path
from . import train as tr
from . import probe
from .train import B,V4,sha,read,rows,dump,PANEL,PIN
from ..expert21 import prompt,encode

def keyed(path,n):
    raw=rows(path)
    data={r["id"]:r for r in raw}
    assert len(data)==len(raw)==n
    return data

def write(path,items):
    with path.open("x",encoding="utf8",newline="\n") as f:
        for row in items:
            print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=f)

def when(item):
    return datetime.fromisoformat(item.rsplit("\n时间: ",1)[1].splitlines()[0])

def private(p,lines):
    if not lines:return p
    return [p[0],dict(p[1],content=p[1]['content']+"\n教师备课（不照抄）\n"+"\n".join(lines))]

def main(out):
    out.mkdir(parents=True,exist_ok=False)
    root=V4/"pack01/v4"
    math=B/"reliable128_20261221_r1/final01/fit.jsonl"
    events=B/"gold_card_audit_20261224_r1/v4_01/rows.jsonl"
    files=[PANEL,root/"sft420.jsonl",root/"tokens.jsonl",root/"dev.jsonl",math,events,Path(__file__)]
    dump(out/"config.json",dict(files={p.as_posix():sha(p) for p in files},parent=PIN,api=0))
    assert sha(math)=="df8272bb178451c1940934d53ec2321d996561a720af521b3ff3903101106c40"
    assert sha(events)=="eeed3c7118ea66848c8d862bf24f93bf8d700b408cf3b4944efe2c5373de5689"
    keys=read(PANEL)["fit"]
    hints=keyed(math,128)
    base=keyed(root/"sft420.jsonl",420)
    tok=keyed(root/"tokens.jsonl",560)
    evidence=keyed(events,420)
    dev=keyed(root/"dev.jsonl",140)
    def students(d):return {k.split("||")[0] for k in d}
    def questions(d):return {r["public"][1]["content"].splitlines()[1] for r in d.values()}
    assert not (students(base)&students(dev) or questions(base)&questions(dev))
    assert len(keys)==128 and set(keys)==hints.keys()<base.keys()==evidence.keys() and base.keys()|dev.keys()==tok.keys()
    fit=[];audit=[]; lengths=[]; same=0; topic_only=[]
    for i,k in enumerate(keys,1):
        x,a,h=base[k],evidence[k],hints[k]
        p=x["public"]
        current,rest=p[1]["content"].split("学情记录\n")
        assert current.strip()=="当前题\n"+a["current"]==h["public"][1]["content"].split("学情记录\n")[0].strip()
        assert not a["missing_events"] and a["revised"]==x["content"]
        card=json.loads(rest.splitlines()[0])
        records=card["可引用历史"]
        assert records==a["shown"] and card["原始历史位置"]==a["positions"]
        assert all(when(t)<=when(a["current"]) for t in records)
        assert p[1]["content"].split("预测诊断：")[-1].splitlines()[0]==x["prediction"]
        note,=[z for z in h["teacher"][1]["content"].split("\n教师备课（不照抄）\n")[1].splitlines() if z.startswith("数学提示：")]
        links=[];details=[]
        for event in a["evidence"]:
            assert records.count(event)==1
            j=records.index(event)
            label=event.rsplit("\n结果: ",1)[1]
            assert label in ("正确","错误")
            q=event.splitlines()[0]
            delta=(when(a["current"])-when(event)).total_seconds()
            pos=a["positions"][j]
            assert delta>=0 and (delta==0)==(pos in card["与当前题同刻的历史位置"])
            same+=int(delta==0)
            opts=next((line for line in event.splitlines() if line.startswith("A: ")),None)
            distinct=len({chunk[3:].strip() for chunk in opts.split("; ")}) if opts else None
            limited=distinct is not None and distinct<2
            details.append(dict(position=pos,shown=j+1,event=event,delta=delta,topic_only=limited))
            if limited:
                topic_only.append(i)
                links.append(f"学情依据：可引用历史第{j+1}条{q}的选项缺少可区分信息，只用题意衔接，不评价答题表现，不说内部题号。")
            else:
                links.append(f"学情依据：可引用历史第{j+1}条{q}，当次作答{label}。只引用题意和可核对的结果，不说内部题号、具体间隔或未记录的解题过程。")
        guide="按公开预测策略引导学生尝试下一步，不推断个人经历或错因，不替学生给出小问或整题答案。"
        if links: guide+="旧题与当前步骤有明确数学联系时再用简短题意衔接。"
        if "image_" in current:guide+="题面未写出的图形条件请先让学生看图确认。"
        teachers=dict(B=p,C=private(p,[note]),D=private(p,links),E=private(p,links+[note,guide]))
        target=tok[k]["target"]
        assert prompt(p)==tok[k]["prompt"] and encode(x["content"])+[151645]==target and len(target)<=320
        lengths.extend(len(prompt(t))+384 for t in teachers.values())
        fit.append(dict(x,full=target,teachers=teachers,teacher=teachers["E"]))
        audit.append(dict(i=i,id=k,train_index=a["i"],current=a["current"],revised=x["content"],original=a["gold"],events=details,math=note,guide=guide,matched=True))
    assert topic_only==[37,43,74]
    assert max(lengths)<=32768
    assert sum(bool(x["events"]) for x in audit)==114 and sum(len(x["events"]) for x in audit)==115
    write(out/"audit.jsonl",audit)
    write(out/"fit.jsonl",fit)
    shutil.copyfile(root/"dev.jsonl",out/"dev.jsonl")
    for arm in "ABCDE":
        tr._inputs(out,arm,False)
        tr._inputs(out,arm,True)
    assert len(probe.cases(fit,"B"))==len(probe.cases(fit,"E"))==450
    manifest=dict(n=128,ids=keys,dev=list(dev),parent=PIN,fit=sha(out/"fit.jsonl"),dev_sha=sha(out/"dev.jsonl"),audit=sha(out/"audit.jsonl"),config=sha(out/"config.json"),ce=sum(len(x["full"]) for x in fit),math=128,history_people=114,history_events=115,same_second=same,topic_only=topic_only,max_context_with_384=max(lengths),api=0)
    dump(out/"manifest.json",manifest)
    print({k:v for k,v in manifest.items() if k not in ("dev","ids")})

if __name__=="__main__":main(Path(sys.argv[1]))
