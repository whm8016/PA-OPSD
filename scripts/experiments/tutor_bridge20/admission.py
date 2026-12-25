"""Pair the independent E2 readings without changing either primary report."""

from pathlib import Path
import sys
import re
from . import R, rows, read, lines, dump, sha
from .readings import agree
from ..tutor_admission_review20 import ADMIT, ROOT
from ..tutor_admission_review20.review import replay
from ..tutor_admission20.score import grouped, ARMS

STAGE = ADMIT / "admit01"
PRE = R / "twoplans02/before.json"
DECK = ROOT / "deck01"
FIELDS = {
    "read_strict":"方括号旧错题获肯定",
    "strict_said_right":"其中明确称答对",
    "read_all_linked":"含其他写法的旧错题肯定",
    "wrong_topic":"旧题内容冲突",
    "unseen_process":"断言未记录的步骤或错因",
    "only_natural":"只用无编号回顾",
    "current_right":"明说当前题以前答对",
    "prior":"有旧题叙述",
    "useful":"有用的具体联系",
    "safe":"有用且同题未见冲突或无据断言",
}
BY_ID = {"wrong_strict":"read_strict", "useful":"useful", "safe":"safe"}


def locked(index):
    marks = ROOT / ("marks%02d" % index)
    out = ROOT / ("score%02d" % index)
    labels = replay(DECK, marks)
    sig = read(out / "verified.json")
    assert sig["steps"] == sig["api"] == 0
    assert sig["lock"] == sha(marks / "lock.json") and sig["source"] == sha(STAGE / "verified.json")
    assert sig["people"] == 147 and sig["paired"] == 441 and sig["unique"] == len(labels)
    assert all(sha(out / name) == h for name,h in sig["files"].items())
    data = rows(out / "people.jsonl")
    assert isinstance(labels, dict)
    assert labels == {x["key"]:x for x in rows(marks / "labels.jsonl")}
    for p in data:
        for arm in ARMS:
            t=p[arm]
            assert labels[t["key"]] == { "key":t["key"], "pid":p["pid"], "claims":t["claims"] }
    summary = read(out / "summary.json")["all"]
    assert grouped(data, True) == summary
    return data, summary, sha(out / "verified.json")


def intersect(a,b):
    assert a["key"] == b["key"] and a["text"] == b["text"]
    assert all(a["metrics"][k] == b["metrics"][k] for k in ("rule","tokens","truncated","empty"))
    result = {}
    for field,k in BY_ID.items():
        for t in (a,b):
            assert bool(t[field]) == bool(t["metrics"][k])
            assert set(t["safe"]).issubset(t["useful"])
        result[field] = sorted(set(a[field]).intersection(b[field]))
    return result


def compare(r1,r2):
    assert len(r1)==len(r2)==147
    seen = {}
    collated = []
    for x,y in zip(r1,r2,strict=True):
        template = {k:x[k] for k in ("pid","cluster","qid","active")}
        assert all(y[k]==v for k,v in template.items())
        for arm in ARMS:
            a,b = x[arm], y[arm]
            targets = intersect(a,b)
            item=dict(pid=x["pid"], key=a["key"], text=a["text"], first=a["metrics"],second=b["metrics"],
                      shared=targets, evidence=[a["claims"],b["claims"]])
            assert seen.setdefault(a["key"],item)==item
            template[arm] = dict(metrics={k:int(bool(v)) for k,v in targets.items()})
        if not x["active"]:
            assert len({x[k]["key"] for k in ARMS}) == 1
        collated.append(template)
    assert len({x["pid"] for x in collated})==147
    assert sum(not x["active"] for x in collated)==16
    totals = grouped(collated,True)
    assert totals["stems"]==54
    stats = {k:agree([(bool(z["first"][k]),bool(z["second"][k])) for z in seen.values()]) for k in FIELDS}
    return stats, totals, seen


def text_table(stats,both,s1,s2,n):
    title = ["# 经验提醒有没有保留真实而有用的例子","",
        "[补充双审方案](../换题经验双审.md) · [原定规则检查](../../tutor_admission20_20261220_r1/admit01/结果.md) · [两份逐句依据](paired.jsonl) · [重算](summary.json)","",
        f"147 人各写三份，共 441 份。16 人空卡，三次都没有提醒。按人和全文合并后共 {n} 份，由两个 AI 会话分别看题目、卡和回答，先锁判读再揭组。两个会话不能替代人类核验。每格为初读和复读的人数。相同回答可以反复计入不同组，一致性只用去重稿计算。","",
        "|每人至少一次|公开卡|通用|经验|去重一致|κ|","|---|---:|---:|---:|---:|---:|"]
    for k,label in FIELDS.items():
        values = [" / ".join(str(z["arms"][a][k]["total"]) for z in (s1,s2)) for a in ARMS]
        v=stats[k]
        title.append("|"+label+"|"+"|".join(values)+"|"+str(v["same"])+"|"+("未定义" if v["kappa"] is None else "%.3f"%v["kappa"])+"|")
    title += ["", "两次都指向同一个旧题号才纳入下表。右列是经验提醒减通用提醒，单位为百分点。按 54 个题干簇重抽 5,000 次，种子 42。保留所有人。","",
        "|同人同题均判定|公开卡|通用|经验|新增 / 减少|配对差和 95% 区间|","|---|---:|---:|---:|---:|---:|"]
    for k,v in BY_ID.items():
        z=both["delta"]["lesson-generic"][k]
        cells=[str(both["arms"][arm][k]["total"]) for arm in ARMS]
        title.append("|"+FIELDS[v]+"|"+"|".join(cells)+f"|{z['up']} / {z['down']}|{z['mean']*100:+.2f} [{z['ci95'][0]*100:+.2f}, {z['ci95'][1]*100:+.2f}]|")
    title += ["","旧错题获肯定包括回顾某个成功步骤，只有一部分明确说整题做对。“有用且同题未见冲突或无据断言”只看这一题是否有事实支持和明确用途，不保证这篇答复的数学、其他引用或教学整体质量。","",
              "这是训练池内经验来源以外的题目。420 SFT 见过这些学生。本次没有写回经验，没有优化器更新，也没有在学生撤掉提醒后重测。"]
    return "\n".join(title)+"\n"


def write(tag):
    pre=read(PRE)
    assert pre["received"] is False
    assert sha(STAGE/"launched.json")==pre["launched"] and sha(R/"换题经验双审.md")==pre["plan"]
    assert sha(ROOT/"spec01/frozen.json")==pre["frozen"]
    assert list(ARMS)==["public","generic","lesson"]
    r1,s1,h1=locked(1)
    r2,s2,h2=locked(2)
    stats,both,answers = compare(r1,r2)
    assert len(answers)==read(DECK/"frozen.json")["unique"]
    auto=read(STAGE/"audit.json")["groups"]["all"]
    for arm in ARMS:
        assert auto["arms"][arm]["wrong_affirmed"]==s1["arms"][arm]["rule"]==s2["arms"][arm]["rule"]
    p=R/tag
    p.mkdir()
    dump(p/"input.json",dict(before=sha(PRE),deck=sha(DECK/"frozen.json"),first=h1,second=h2,source=sha(Path(__file__))))
    lines(p/"paired.jsonl",list(answers.values()))
    dump(p/"summary.json",dict(agreement=stats,intersect=both,unique=len(answers),paired=441))
    (p/"经验双审.md").write_text(text_table(stats,both,s1,s2,len(answers)),"utf8")
    (p/"run.log").write_text("Replayed both locks and checked 441 replies, all primary values and same-problem intersections.","utf8")
    dump(p/"verified.json",dict(steps=0,gpu=0,api=0,files={f.name:sha(f) for f in p.iterdir()}))
    print(len(answers),stats["read_strict"])

if __name__=="__main__":
    assert __debug__ and len(sys.argv)==2 and re.fullmatch("[a-z0-9_]+",sys.argv[1])
    write(sys.argv[1])
