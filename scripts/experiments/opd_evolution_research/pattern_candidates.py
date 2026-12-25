"""Optional offline proposal generator. Look only at source rows, never at the future gate."""

import argparse
import re
from collections import defaultdict
from pathlib import Path

from .adaptive import induction as ind
from .adaptive import mine, policy
from .adaptive.panel import RUN, dump, rows, sha
from .common import hashstr


def analogy(x):
    """A repeated comparison is a review lead. It is not itself an incorrect response."""
    for m in re.finditer(
        r"[^。！？\n]{0,27}\[\d+\][^。！？\n]{0,24}(?:很像|一样|类似)[^。！？\n]{0,36}",
        x["reply"],
    ):
        if "history" in x["tags"]:
            return m[0]


def groups(cases):
    # Select the most specific common label among equivalently supported topic groups.
    labels = defaultdict(list)
    for x in cases:
        if analogy(x):
            for tag in x["topics"]:
                if tag not in {"整数", "数与运算", "运算求解", "四则混合运算"}:
                    labels[tag].append(x)
    seen = set()
    for label, xs in sorted(
        labels.items(), key=lambda kv: (-len(kv[1]), -len(kv[0]), kv[0])
    ):
        key = tuple(sorted(x["cluster"] for x in xs))
        if len(set(key)) < 3 or key in seen:
            continue
        seen.add(key)
        yield dict(
            topic=label,
            trigger="history",
            exclude=[],
            error="多次直接类比旧题，待查是否缺少支持当前步骤的数学联系",
            action=f"引导{label}时先指明旧题中的哪个数量关系能帮助本题的哪一步，再请学生尝试迁移",
            evidence=[dict(idx=x["idx"], quote=analogy(x)) for x in xs],
            **{"except": "说不清共同关系时不做类比，改为追问本题关键约束"},
        )


def proposals(cases):
    assert len({x["cluster"] for x in cases}) == len(cases)
    chosen = {}
    for level, options in (
        ("topic", groups(cases)),
        ("strategy", [ind.time_conflicts(cases)]),
        ("principle", [ind.overclaims(cases)]),
    ):
        for c in options:
            if c and not ind.check(c, level, cases, list(chosen.values())):
                chosen[level] = c
                break
    return chosen


def reviewed(judge, out, cases):
    """Use a fresh authorization for at most two reviews per proposed level. No generation calls."""
    candidates = proposals(cases)
    return ind.induce(
        judge, out, cases, supplied={k: candidates.get(k, {}) for k in ind.LEVELS}
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    args = parser.parse_args()
    assert __debug__ and re.fullmatch("[a-z0-9_]+", args.name)
    out = RUN / args.name
    out.mkdir(parents=True)
    dump(
        out / "plan.json",
        dict(
            source=mine.PIN,
            code={
                str(f): sha(f)
                for f in (Path(__file__), Path(ind.__file__), Path(mine.__file__))
            },
            api=0,
            updates=0,
            status="exploratory_after_inspection",
        ),
    )
    cases = mine.reconstruct()
    dump(out / "cases.json", cases)
    cs = proposals(cases)
    dump(out / "proposals.json", cs)
    # Contrast against all other high-scoring sources. Do not treat low score as error ground truth.
    panels, _ = mine.panels()
    all_rows = []
    for r in ("r1", "r2"):
        preds = {
            v["idx"]: v["content"]
            for v in rows(mine.OLD / (r + "_source") / "result/outputs.jsonl")
        }
        grades = rows(
            mine.OLD
            / "attempt_20261219_182703_288701"
            / (r + "_review")
            / "source/grades.jsonl"
        )
        for x in panels[r + "_source"]:
            i = x["idx"]
            v = next(v for v in grades if v["idx"] == i)
            assert v["body"] == hashstr(preds[i])
            all_rows.append(
                dict(
                    idx=i,
                    reply=preds[i],
                    context=x["public"][1]["content"],
                    tags=x["tags"],
                    group="low"
                    if min(v["scores"][k] for k in policy.KEYS[:4]) <= 2
                    else "other",
                )
            )
    summary = {}
    for kind, sign in (
        ("analogy", analogy),
        ("time", ind.time_conflicts),
        ("process", ind.overclaims),
    ):
        ids = (
            {x["idx"] for x in all_rows if sign(x)}
            if kind == "analogy"
            else {e["idx"] for e in sign(all_rows).get("evidence", [])}
        )
        summary[kind] = {
            k: dict(
                total=sum(x["group"] == k for x in all_rows),
                matched=[
                    x["idx"] for x in all_rows if x["group"] == k and x["idx"] in ids
                ],
            )
            for k in ("low", "other")
        }
    dump(
        out / "checks.json",
        dict(
            signals=summary,
            proposal_levels=list(cs),
            api=0,
            updates=0,
            independent_precision=None,
        ),
    )
    print(summary, list(cs))


if __name__ == "__main__":
    main()
