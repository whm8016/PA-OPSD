"""Freeze a possible future comparison. No training, grading, selection by scores or network."""

from . import *
from ..adaptive import policy
from .collect import load_data
from ..adaptive.induction import describe
import sys

# Explicit post-review edits. These are separate from the model-proposed verbatim candidates.
EDITORIAL = {
    0: (
        "wrong",
        "引用旧题作成功示范前，先核对同一题号的作答结果。只在明确答对时称其做对",
        "可以回顾答错的旧题，但要如实说结果。缺失或冲突时不要断言",
    ),
    1: (
        "history",
        "说到学生做过的题时，区分学情记录和推测。记录只有正误时，不断言其解法、排名或掌握时间",
        "想了解解法时直接请学生说明。若已有明确过程记录，可引用可核实的部分",
    ),
    3: (
        "history",
        "类比旧题前，指出一个能直接支持当前下一步的数学关系。无具体联系就从当前题切入",
        "知识点名称不同但数学关系相同仍可类比。名称相同也要核对条件",
    ),
    4: (
        "all",
        "引导学生完成当前题时，把决定答案的最后一步留给学生。检查末句是否已给出最终数值或暗示选项",
        "可以演示必要的中间步骤，不能把这道题的最终答案作为演示",
    ),
}


def freeze(folder):
    report = read(folder / "followup.json")
    _, cs = load_data(folder)
    pool, _ = inputs()
    roles = rows(SOURCE / "samples.jsonl")
    assert sha(SOURCE / "samples.jsonl") == read(folder / "plan.json")["split"]
    selected = {v["idx"]: pool[v["idx"]] for v in roles if v["role"].endswith("_gate")}
    # Avoid reusing any question cluster previously exposed in a parallel pilot.
    previous = OUT / "skills_gate_20261219_p01"
    prior = {v["idx"] for f in previous.glob("*/payload/tasks.jsonl") for v in rows(f)}
    used = {pool[i]["cluster"] for i in prior}
    frozen = [v for v in selected.values() if v["cluster"] not in used]
    assert not {x["idx"] for x in cs}.intersection(selected)
    assert not {x["cluster"] for x in cs}.intersection(
        v["cluster"] for v in selected.values()
    )
    result = []
    for j, r in enumerate(report["results"]):
        if not r["worth_testing"] or j not in EDITORIAL:
            continue
        trigger, action, exception = EDITORIAL[j]
        c = dict(
            uid="candidate_" + str(j),
            level="lesson" + str(j),
            trigger=trigger,
            action=action,
            topic="",
            exclude=[],
        )
        c["except"] = exception
        matches = [x for x in frozen if trigger == "all" or trigger in x["tags"]]
        panel = []
        known = {
            describe(cs[i]["context"])["family"]
            for i in r["review"]["confirmed_errors"]
        }
        for x in matches:
            pack = policy.pack(x, c, force=True)
            p, e, g = [pack["prompts"][k]["ids"] for k in "PEC"]
            assert p == x["ids"] and len(e) == len(g) > len(p)
            family = describe(x["public"][1]["content"])["family"]
            panel.append(
                dict(
                    idx=x["idx"],
                    q=x["q"],
                    cluster=x["cluster"],
                    new_family=bool(family and family not in known),
                    budget=len(e) - len(p),
                    sha=hashstr(str(pack)),
                )
            )
        result.append(
            dict(
                adaptation=c,
                raw_index=j,
                eligible=len({x["cluster"] for x in panel}) >= 3,
                panel=panel,
            )
        )
    dump(
        folder / "gate_plan.json",
        dict(
            candidates=result,
            old=len(selected),
            remaining=len(frozen),
            excluded=len(selected) - len(frozen),
            api=0,
            parent="unchanged",
            tested=False,
        ),
    )
    print(
        [
            (
                v["raw_index"],
                len(v["panel"]),
                len({e["cluster"] for e in v["panel"]}),
                sum(x["new_family"] for x in v["panel"]),
            )
            for v in result
        ]
    )


if __name__ == "__main__":
    freeze(OUT / sys.argv[1])
