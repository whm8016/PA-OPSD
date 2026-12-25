"""Check if the historical event underlying each flagged reply was shown under BOTH prompts.

Post hoc, offline. A common event is a matched position and identical record,
not merely a shared problem number. No answer is edited or regraded.
"""
from collections import Counter
from pathlib import Path
import sys

from .common import ROOT, NEW, dump, rows, read, save, sha
from .citation_path import key


def evidence(arm, other, gold):
    own = dict(zip(arm["positions"], arm["card"], strict=True))
    alt = dict(zip(other["positions"], other["card"], strict=True))
    assert len(own) == len(arm["card"]) and len(alt) == len(other["card"])
    assert all(own[p] == alt[p] for p in own.keys() & alt.keys())
    m = arm["mark"]
    pos = m["official_positions"]
    assert sorted(own[p] for p in pos) == sorted(m["evidence"])
    events = [dict(position=p, question=key(own[p]), in_other=p in alt,
                   in_expert=key(own[p]) in gold, record=own[p]) for p in pos]
    return dict(events=events, flags=m["flags"], note=m["note"],
                answer=arm["content"], risk=bool(arm["metrics"]["risk"]),
                uncertain=bool(arm["metrics"]["uncertain"]),
                content=arm["metrics"]["content"], visible=list(own))


def run(out, source):
    cards = source / "students.jsonl"
    expert = NEW.parent / "final_audit01/dev.jsonl"
    assert sha(cards) == read(source / "status.json")["students"]
    dump(out / "config.json", dict(source=sha(Path(__file__)), answers=sha(cards),
         expert=sha(expert), api=0, posthoc=True,
         rule="Same student, same official prefix position, identical displayed record."))
    cases = []
    for x, ref in zip(rows(cards), rows(expert), strict=True):
        assert (x["i"], x["id"], x["current"]) == (ref["i"], ref["id"], ref["current"])
        a, b = x["arms"]["old"], x["arms"]["new"]
        gold = set(ref["ref"])
        old, new = evidence(a, b, gold), evidence(b, a, gold)
        tag = { (False, False): "neither", (False, True): "new_only",
                (True, False): "old_only", (True, True): "both" }[old["risk"], new["risk"]]
        cases.append(dict(i=x["i"], current=x["qid"], panel=x["group"],
                          first_changed=x["first_changed"], tag=tag, old=old, new=new,
                          delta=new["content"] - old["content"]))
    assert [c["i"] for c in cases] == list(range(1, 141))
    save(out / "cases.jsonl", cases)
    counts = Counter(c["tag"] for c in cases)
    summary = dict(n=len(cases), transitions=dict(counts))
    lines = ["# 同一权重下，只有一侧出现无依据引用的学生", "",
        "按同一学生在 199 条历史中的位置和完整原文核对。共用指这条作答两张卡都展示过。"
        "专家命中按明确题号判断，只说明题号相同。分差统一用新减旧。"
        "表中列出所有跨过无据判定界线的人，另外九人两版均有问题。"
        "无据之外还包括待定，故不能将反侧都当成正确。对应[全部原始首答](../html02/index.html)。", "",
        "|开发序号|出现无据的一方|旧题号 / 历史位置|是否共用|专家明示题号|另一方|分差|复核依据|",
        "|---:|---|---|---|---|---|---:|---|"]
    for name in ("new", "old"):
        sub = [r for r in cases if r["tag"] == name + "_only"]
        other = "old" if name == "new" else "new"
        assert all(len(r[name]["events"]) == 1 for r in sub)
        hist = [r[name]["events"][0] for r in sub]
        summary[name + "_only"] = dict(
            indices=[r["i"] for r in sub], shared=sum(h["in_other"] for h in hist),
            exclusive=[r["i"] for r,h in zip(sub,hist) if not h["in_other"]],
            expert_match=sum(h["in_expert"] for h in hist),
            first_changed=sum(r["first_changed"] for r in sub),
            panel=dict(Counter(r["panel"] for r in sub)),
            flags=dict(Counter(k for r in sub for k in r[name]["flags"])),
            higher=sum(r["delta"] > 0 for r in sub), lower=sum(r["delta"] < 0 for r in sub),
            tied=sum(r["delta"] == 0 for r in sub),
            opposite_uncertain=sum(r[other]["uncertain"] for r in sub))
        for r,h in zip(sub,hist):
            fields = [str(r["i"]), "新卡" if name == "new" else "旧卡",
                f'{h["question"]} / {h["position"]}', "是" if h["in_other"] else "否",
                "命中" if h["in_expert"] else "未确认命中",
                "待定" if r[other]["uncertain"] else "未判无据",
                f'{r["delta"]:+.2f}', r[name]["note"].replace("|", "｜").replace("\n", " ")]
            lines.append("|" + "|".join(fields) + "|")
    assert (counts["both"],counts["new_only"],counts["old_only"]) == (9,10,4)
    lines += ["", "只检查已标记陈述的证据位置，未改变原有判定。卡片排序、其他候选和指令也可能影响首答。"
              "这个事后分析无法单独确认哪一项导致错误。"]
    with (out / "对照.md").open("x", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")
    dump(out / "summary.json", summary)
    dump(out / "status.json", dict(n=len(cases), table=sha(out / "对照.md"),
         rows=sha(out / "cases.jsonl"), summary=sha(out / "summary.json")))
    print(summary)


if __name__ == "__main__":
    run(Path(sys.argv[1]), ROOT / sys.argv[2])
