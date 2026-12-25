"""Mine candidates on the fixed fit panel. These flags are evidence, never additional labels."""

import re
from collections import Counter

from . import R, card, dump, lines, load, qid, read, rows


def mine():
    fit, _ = load()
    feedback = rows(R / "feedback_source.jsonl")
    active = [x["i"] for x in feedback if x["used"]]
    history = [4, 11, 23, 24, 26, 27, 34, 35, 37, 38, 43, 60, 78, 79, 80, 89, 102]
    bridge = [9, 10, 25, 40, 45, 77, 84, 99, 113, 116]
    picture = [16, 18, 36, 39, 42, 58, 70, 73, 83, 88, 91, 95, 107, 109, 117]
    assert set(history + bridge + picture) <= set(active) and len(
        set(history + bridge + picture)
    ) == len(history + bridge + picture)

    def label(i):
        return (
            "历史题号或对错"
            if i in history
            else "跨题类比与解法归因"
            if i in bridge
            else "缺图与图形条件"
            if i in picture
            else "数学关系与运算"
        )

    tags = []
    for i in active:
        x = fit[i]
        text = feedback[i]["text"]
        quote = re.split("[｜|]", text)[1]
        records = {
            h.splitlines()[0][1:-1]: h.split("结果: ")[-1].strip()
            for h in card(x)["可引用历史"]
        }
        cites = set(re.findall(r"\[(\d+)\]", quote)) - {qid(x)}
        tags.append(
            dict(
                display=i + 1,
                group=label(i),
                qid=qid(x),
                quote=quote,
                visible={k: records.get(k, "未列入") for k in sorted(cites)},
                text=text,
            )
        )
    counts = Counter(x["group"] for x in tags)
    by = Counter(
        v for x in tags if x["group"] == "历史题号或对错" for v in x["visible"].values()
    )
    print(counts, by)
    if not (R / "review_topics.jsonl").exists():
        lines(R / "review_topics.jsonl", tags)
    assert rows(R / "review_topics.jsonl") == tags
    cand = [
        dict(
            rule="先定位可见旧题，再核对作答结果。无证据不能说做对或掌握。",
            field="题号、先后、作答结果",
            source=[5, 12, 24, 25],
            reject="写出不可见题号，或把错误说成做对",
        ),
        dict(
            rule="题型相似时先对齐已知量、所求量、约束方向，再决定能否类比。历史正确不足以推出具体解法。",
            field="题面关系、已知量、目标量、约束、解法是否可见",
            source=[10, 26, 78, 85],
            reject="从对错推出学生用过的解法，或题目条件其实相反",
        ),
        dict(
            rule="图形题的底和高必须有文字或图像证据支持配对。无法确认则先让学生找垂直标记。",
            field="图像是否可见、垂直关系的来源",
            source=[37, 43, 96],
            reject="从缺失的图推出某条边必为底",
        ),
        dict(
            rule="写等式前给每个数绑定角色，先检查变化方向，再检查约束。",
            field="数量关系、差的方向、商余约束",
            source=[3, 125, 126],
            reject="减数变小却说差变小，或漏算等式中的常数项",
        ),
    ]
    for r in cand:
        assert all(i - 1 in active for i in r["source"])
        r["source_questions"] = sorted({qid(fit[i - 1]) for i in r["source"]})
        r["eligible_for_inheritance"] = False
    if not (R / "evolution_candidates.json").exists():
        dump(R / "evolution_candidates.json", cand)
    assert read(R / "evolution_candidates.json") == cand


if __name__ == "__main__":
    mine()
