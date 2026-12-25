"""Check reply and score identities against returned tokens, then display exact cases."""

import csv, sys, shutil, re
from collections import Counter
from .analysis import arms, names
from .panel import root, read, obj, sha, dump, here
from statistics import mean

out = root / sys.argv[1]
packet = root / "gpu02/result"
data = read(out / "paired.jsonl")
sc = obj(out / "summary.json")
assert sc["calls"] == len(list((root / "content/calls").glob("*.claim"))) <= 154
assert obj(root / "gpu02/verified.json")["sha"] == sha(packet / "responses.jsonl")
assert read(packet / "responses.jsonl")[:9] == read(root / "short02/short.jsonl")
raw = {(x["i"], x["arm"]): x["content"] for x in read(packet / "responses.jsonl")}
answers = {}
for r in data:
    for a, v in r["views"].items():
        i = r["row"]
        assert v["content"] == raw[i, "B" if a == "A" and not r["changed"] else a]
        f = root / "content/calls" / (v["key"] + ".score")
        saved = obj(f)["scores"] if f.exists() else None
        assert v["scores"] == saved
        scores = (
            [
                saved[key + "_score"]
                for key in ("history", "strategy", "coherence", "comprehension")
            ]
            if saved
            else []
        )
        if scores:
            assert v["values"] == [mean(scores), *scores, saved["overall_score"]]
        answers[i, a] = v
assert len(answers) == 160
for k, e in sc["effects"].items():
    delta = []
    for r in data:
        i = r["row"]
        a = answers[i, k[0]]["values"][0]
        b = answers[i, k[-1]]["values"][0]
        if a and b:
            delta.append(a - b)
    assert e["paired"] == len(delta) and abs(e["delta"][0] - mean(delta)) < 1e-10
    assert e["win_tie_loss"] == [
        sum(x > 0 for x in delta),
        delta.count(0),
        sum(x < 0 for x in delta),
    ]
with (out / "逐条回复.csv").open(encoding="utf-8-sig") as stream:
    entries = list(csv.DictReader(stream))
    assert len(entries) == 160 and all(
        answers[int(x["训练行"]), x["组别"][0]]["content"] == x["原始回复"]
        for x in entries
    )
notes = dict(
    t.split("|", 1)
    for t in (here / "reading.psv").read_text(encoding="utf-8-sig").splitlines()
)
with (out / "真实回复选读.md").open("x", encoding="utf8") as f:

    def put(t):
        print(t + "\n", file=f)

    put("# 从旧题到本题，教师实际说了什么")
    put(
        "下文逐字保留回复，包括错误计算、原题号、重复语句和备课提示。分数是 LongTutor 四项的均值。示例按要解释的现象选取，整体效果见[全部配对统计](配对统计.md)。"
    )
    for i, condition, title in [
        (42, "ABMPX", "四数和，换题与追问的区别"),
        (66, "ABM", "漏零，先分清是哪个数变了"),
        (45, "BMPX", "同一道班级人数题，第一名学生"),
        (154, "ABMPX", "同一道班级人数题，第二名学生"),
        (50, "ABMX", "配到了同一步骤，却算错了旧题"),
        (7, "BM", "旧题数字带入当前题"),
        (263, "ABP", "跨题迁移与同模板复习"),
        (127, "MP", "把备课内容直接说给学生听"),
    ]:
        x = next(t for t in data if t["row"] == i)
        put("## 第 " + str(i) + " 行　" + title)
        put("**当前题 " + x["qid"] + "**　" + x["stem"])
        if "A" in condition:
            put("**原卡旧题 " + x["old"] + "**　" + x["old_stem"])
        put("**结构表旧题 " + x["new"] + "**　" + x["new_stem"])
        put("**提供给教师的联系**　" + x["shared"] + "。" + x["delta"])
        for a in condition:
            v = answers[i, a]
            m = v["values"][0]
            put("**" + a + " " + names[a] + "**　" + (f"{m:.2f} 分" if m else "缺失"))
            put("> " + v["content"].replace("\n", "\n> "))
        put("**复核**　" + notes[str(i)])
count = {
    a: sum(
        bool(re.search(r"\[\d+\]", v["content"]))
        for (i, t), v in answers.items()
        if a == t
    )
    for a in arms
}
dump(
    out / "review.json",
    dict(
        reviewer="Codex",
        positions=len(answers),
        observed=len(raw),
        calls=sc["calls"],
        offline_api=0,
        bracketed_qid=count,
        files={p.name: sha(p) for p in out.iterdir() if p.is_file()},
    ),
)
print("checked", len(answers), count)
