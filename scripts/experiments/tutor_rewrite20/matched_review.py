"""Local review of two frozen review sets. No model calls."""

from collections import Counter
from statistics import mean
from pathlib import Path
import csv, sys, shutil, re
from ..tutor_critic20 import C, PRE, NOTES, DRAFT, sha, read, rows, dump, lines
from ..tutor_feedback20.qualify import qualify

REV = C / "result/reviews.jsonl"
OLD = C.parent / "review_audit02/by_person.jsonl"
RECALC = C.parent / "matched_audit01/people.jsonl"
BOOK = Path(__file__).with_name("own_notes.tsv")
PINS = {
    REV: "e133047b7e1e356c7688b5e231424d9f6bca33d6d089f0b2b51188369b150394",
    OLD: "090d1a2ed6df735d3e8a9b16766af06c36c98d9b9404ede1bf43a54730b757c8",
    RECALC: "cec08d00029f41a0a47cb6d4d98cee6683a6793f8945996ae740123200ac1b22",
}
HISTORY = {4, 11, 24, 26, 27, 34, 35, 37, 38, 43, 79, 80, 102}


def block(data):
    info = {"n": len(data), "questions": len({z["qid"] for z in data})}
    for k in ("dk", "own"):
        info[k] = dict(
            kinds=dict(Counter(t[k]["kind"] for t in data)),
            codes={v: sum(t[k]["code"] == v for t in data) for v in "VCNX-"},
            first_risk=sum(t[k]["first_risk"] for t in data),
        )
    info["pairs"] = {
        v: {
            w: sum(t["dk"]["code"] == v and t["own"]["code"] == w for t in data)
            for w in "VCNX-"
        }
        for v in "VCNX-"
    }
    if data and all(z["trigger"] for z in data):
        info["p_id"] = {k: mean(t["p_id"][k] for t in data) for k in data[0]["p_id"]}
    return info


def run(job):
    assert all(sha(p) == v for p, v in PINS.items())
    assert read(PRE / "frozen.json")["labels"] == sha(NOTES)
    assert read(PRE / "frozen.json")["drafts"] == sha(DRAFT)
    with BOOK.open("r", encoding="utf8") as f:
        reviews = list(csv.DictReader(f, delimiter="\t"))
    labels = {int(r["i"]): r for r in reviews}
    assert len(labels) == len(reviews) == 109
    data = []
    for i, (c, d, p, y, s) in enumerate(
        zip(*map(rows, (REV, OLD, RECALC, NOTES, DRAFT)), strict=True)
    ):
        assert c["id"] == d["id"] == p["id"] == y["id"] == s["id"]
        assert c["i"] == i == d["i"] == y["index"] and s["content"] == d["draft"]
        assert c["kind"] == qualify(c["text"], d["draft"], c["finish"])
        assert (i in labels) == (c["kind"] == "used")
        r = labels.get(
            i, dict(qid=p["qid"], code="-", note="无通过的引文，不作语义判定。")
        )
        assert d["qid"] == y["q"] == p["qid"] == r["qid"]
        assert (i in HISTORY) == (p["trigger"] and d["topic"] == "历史题号或对错")
        if i in HISTORY:
            assert f"[{p['observed']}]" in d["review"]
        assert (d["kind"] == "used") == p["active"]["dk_old"]
        assert (c["kind"] == "used") == p["active"]["self_open"]
        data.append(
            dict(
                i=i,
                id=c["id"],
                qid=p["qid"],
                question=d["question"],
                visible=d["visible"],
                counts=d["counts"],
                draft=d["draft"],
                old_math=y["label"],
                trigger=p["trigger"],
                first=p["observed"],
                p_id={k: x["p_id"] for k, x in p["values"].items()}
                if p["trigger"]
                else {},
                dk=dict(
                    kind=d["kind"],
                    review=d["review"],
                    code=d["code"],
                    note=d["note"],
                    first_risk=i in HISTORY,
                ),
                own=dict(
                    kind=c["kind"],
                    review=c["text"],
                    code=r["code"],
                    note=r["note"],
                    first_risk=False,
                ),
            )
        )
    common = [z for z in data if z["own"]["kind"] == z["dk"]["kind"] == "used"]
    risk = [z for z in data if z["trigger"]]
    paired = [z for z in common if z["trigger"]]
    assert [len(s) for s in (data, common, risk, paired)] == [128, 63, 25, 16]
    summary = dict(
        all=block(data),
        common=block(common),
        risk=block(risk),
        paired_risk=block(paired),
        targeted=block([t for t in risk if t["i"] in HISTORY]),
        other=block([t for t in risk if t["i"] not in HISTORY]),
        math=block([t for t in data if t["old_math"] == "wrong"]),
    )
    assert summary["common"]["own"]["codes"] == dict(V=2, C=17, N=18, X=26, **{"-": 0})

    def fmt(key):
        x = summary[key]["p_id"]
        return " | ".join(
            f"{x[k] * 100:.2f}%"
            for k in (
                "baseline",
                "live",
                "dk_old",
                "self_open",
                "dk_redacted",
                "self_redacted",
            )
        )

    report = """# 同一原稿的 DK 与 7B 审稿核对

2026-12-20，Codex 单人阅读原稿、题面、公开卡和两份意见。训练 128 人的既有 420 SFT 原稿，模型未更新，新生成、裁判、API 均为零。沿用 [旧 DK 逐条依据](../review_audit02/判读.md)，新增 7B 逐条意见。未遮蔽来源，既有 DK 判读在前，主观判例需复核。只判断这一条意见能否改正真实问题，不能把无意见当成稿件无错。

|来源|有原文引证|保留|未决|引文不合|触顶|V 有据且确有可修问题|C 须补条件|N 原句未必错|X 有反例或冲突|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|DK，128 稿|74|31|0|12|11|47|17|5|5|
|7B，128 稿|109|4|9|6|0|3|22|39|45|
|DK，两方引文均通过|63|0|0|0|0|39|15|4|5|
|7B，两方引文均通过|63|0|0|0|0|2|17|18|26|

共同 63 人，双方均 V 的 1 人，只有 DK 为 V 的 38 人，只有 7B 为 V 的 1 人，其余 23 人两方无 V。下表行是 DK，列是 7B。X 指建议中至少一项主张有反例，N 可能有数学上正确的补充。V 也不保证适合直接展示给学生。

|配对|7B V|7B C|7B N|7B X|
|---|---:|---:|---:|---:|
"""
    for v, t in summary["common"]["pairs"].items():
        if v != "-":
            report += f"|DK {v}|" + "|".join(str(t[w]) for w in "VCNX") + "|\n"
    report += f"""
7B 的三条 V 用从 0 起算的原编号。i87 用全部路线减去经过市中心的路线，i91 用垂直关系判断对应底，i104 给出被除数与除数的两条正确方程。i91 与 i87 的引句只覆盖错误上下文的一部分。若要求被引短语本身就明确断言错误，二者还需收紧。反例 i6 把 17×49+16 算成 833，i51 引文省去原稿已有的厘米再指出单位缺失，i26 把第一问的只买一种糖改成第二问的分别买一种。i120 两位小数题中两方均 X，DK 忽略四舍五入与去尾后两数之差只能为 0 或 0.1，7B 则把整数部分直接定为 50。

## 是否真的指出首个题号的风险

25 份事前限定的风险稿含卡外编号 13 份、只有错记录且相邻措辞肯定 12 份。DK 有 20 条引文通过，其中 13 条意见直接点明首个题号风险，8 V、5 C。7B 有 21 条通过，明确指出该风险 0 条。双方共同通过的 16 人中为 11 对 0。7B 的专门查号分类与这里的开放审稿是两种不同任务。卡外只说明卡内不能证实，未必是虚构。

|固定轨迹，完整可证成功题号的概率|原教师|规则|DK|7B|DK 隐引文|7B 隐引文|
|---|---:|---:|---:|---:|---:|---:|
|25 人，缺意见用原教师| {fmt("risk")} |
|16 人，共同合格| {fmt("paired_risk")} |
|13 人，DK 明确指出首号风险| {fmt("targeted")} |
|12 人，DK 其余或无意见| {fmt("other")} |

按意见主题划分仅用于事后解释，存在选择差异。已知原稿含左括号，教师在同前文下接成功编号的概率变化不能说明它会主动引用、会在新稿修正或会提升实际教学。[独立前向复核](../matched_audit01/复核.md) 给出 25 人按题重采样的区间。

[128 原稿、两方原选择、意见和逐条依据](records.jsonl)　[配对统计](summary.json)　[7B 判读表](own_notes.tsv)
"""
    lines(job / "records.jsonl", data)
    dump(job / "summary.json", summary)
    (job / "原稿意见复判.md").write_text(report, "utf8")
    for p in (BOOK, Path(__file__)):
        shutil.copyfile(p, job / p.name)
    dump(
        job / "verified.json",
        dict(
            ok=True,
            n=128,
            steps=0,
            api=0,
            inputs={str(p): sha(p) for p in (*PINS, NOTES, DRAFT)},
            outputs={p.name: sha(p) for p in job.iterdir()},
        ),
    )


if __name__ == "__main__":
    assert __debug__ and len(sys.argv) == 2 and re.fullmatch("[a-z0-9_]+", sys.argv[1])
    job = C.parent / sys.argv[1]
    job.mkdir(exist_ok=False)
    run(job)
