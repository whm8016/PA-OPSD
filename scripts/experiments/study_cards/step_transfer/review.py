"""Secondary unblinded audit on the 36 previously selected no-image mathematical problems."""

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from tokenizers import Tokenizer

from ..grounded_opd.fallback import inspect
from ..harness.audit import paired
from ..harness.cross_analysis import flip
from ..lesson_rank.pack import REP
from .metric import extract, load, read, sha, task, write

# Only claims about current mathematics. A question suggesting a false premise
# is marked uncertain when a later step corrects it or no commitment is made.
ERROR = {
    4: "把两个差的比用于恢复原被减数。应算两差之差，再除以9。",
    9: "137减掉22倍除数得到的是余数5，不能说剩下的是除数。",
    25: "把3+6说成15。方程应合并为7倍除数加12等于68。",
    30: "称B中6在等号右侧。实际B为6+7a=43。",
    52: "把变化量说成倍数，并用3150除以90。应除以9。",
    54: "将和减差说成大数加小数减小数。实际是两倍小数。",
    62: "把50+10当成树的总数，又减10求大数。总数为50。",
    73: "结论9倍正确，解释却写成10倍减原来的9倍，应减1倍。",
    106: "把3240说成90的10倍。",
    122: "两种树各减10后右边只减了10，且同减不能消除数量差。",
}
UNCLEAR = {
    27: "开头问题将乙区增加算进甲区，随后合计式正确。",
    32: "给出多个探索问题，未明确区分各种可能性。",
    55: "3+5后问十位会多几个十，可能引起无必要的进位联想。",
    65: "末问其余两角和小于多少及排除法，没有给出可判定的错误数值。",
    72: "追问两个差是不是10倍，后面算式正确。",
    79: "说先缩到两人但直接计算四人，后续乘法正确。",
    113: "混用距离和运费，按最近安排缺乏两地联动证明。",
    125: "按需求和单价贪心没有给出可验证的完整分配。",
    133: "提示两个新角，未说明新行和新列交点只算一次。",
    139: "反问差变为原来3倍，原差为0，未作肯定断言。",
}
CHECKS = {
    "3816": "10份与1份相差9份，没写错的减数抵消。这里只提示份数，仍需学生计算两差之差。",
    "2287": "137＝22×□＋5，同减5后才能除以22。",
    "2277": "转6块后差为两段6，3份减1份为2份。",
    "2431": "先扣掉商和余数，得到被除数与除数的和。再用被除数＝6倍除数＋3。",
    "1337": "先合并两区增减得到新总数，再按2比1分配。",
    "443": "确定一人后余下的候选人数依次减少1。",
}


def run(root, out):
    assert __debug__
    out.mkdir()
    lock = load(root / "write04/lock.json")
    assert lock["input"] == sha(root / "input02/public.jsonl") and lock[
        "output"
    ] == sha(root / "write04/responses.jsonl")
    inputs = read(root / "input02/public.jsonl")
    preds = read(root / "write04/responses.jsonl")
    data = read(REP / "math_audit.jsonl")
    audit = {int(v["index"]) + 1: v for v in data}
    assert len(audit) == 36 and len({v["qid"] for v in data}) == 13
    assert ERROR.keys().isdisjoint(UNCLEAR) and set(ERROR) | set(UNCLEAR) <= set(audit)
    tok = Tokenizer.from_file(
        ".codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json"
    )
    allrows = []
    details = []
    for i, (v, z) in enumerate(zip(inputs, preds, strict=True), 1):
        assert v["id"] == z["id"]
        q = extract(v["public"])[0]
        trace = z["trace"]
        changed = trace["reason"] == "transfer"
        assert changed == (z["content"] != v["base"])
        row = {
            "i": i,
            "id": v["id"],
            "qid": q,
            "changed": changed,
            "action": trace["action"],
            "reason": trace["reason"],
            "strategy": trace["strategy"],
            "retained": trace.get("retained", False),
        }
        for k, text in [("base", v["base"]), ("new", z["content"])]:
            length = len(tok.encode(text, add_special_tokens=False))
            f = inspect(v["public"], text, length)
            row[k] = {
                "tokens": length,
                "backed": bool(f["has_good"] and not (f["wrong"] or f["off"])),
                "wrong": f["wrong"],
                "off": f["off"],
            }
        if changed:
            assert row["new"]["tokens"] <= 192 and row["new"]["backed"]
        allrows.append(row)
        if i not in audit:
            continue
        assert q == audit[i]["qid"]
        before = (
            "error" if i in ERROR else "unclear" if i in UNCLEAR else "not_identified"
        )
        after = "not_identified" if changed else before
        details.append(
            {
                "i": i,
                "id": v["id"],
                "qid": q,
                "changed": changed,
                "check": audit[i]["check"],
                "old": before,
                "new": after,
                "note": ERROR.get(i, UNCLEAR.get(i, "")),
                "review": CHECKS[q] if changed else "沿用原文",
                "question": task(v["public"])[0],
                "original": v["base"],
                "response": z["content"],
            }
        )
    assert len(details) == 36 and sum(v["changed"] for v in details) == 17
    write(out / "paired.jsonl", allrows)
    write(out / "math.jsonl", details)
    result = {
        "cases": Counter(v["reason"] for v in allrows),
        "math": {},
        "binding": lock,
    }
    for name, group in [
        ("full", details),
        ("changed", [x for x in details if x["changed"]]),
    ]:
        a, b = [[int(x[k] == "error") for x in group] for k in ["old", "new"]]
        result["math"][name] = {
            "old": Counter(x["old"] for x in group),
            "new": Counter(x["new"] for x in group),
            "paired": paired(group, a, b),
            "flip_p": flip(
                [x["qid"] for x in group], [j - i for i, j in zip(a, b, strict=True)]
            ),
        }
    for name, group in [
        ("all", allrows),
        ("selected", [x for x in allrows if x["changed"]]),
    ]:
        result[name] = {
            "n": len(group),
            "q": len({x["qid"] for x in group}),
            "retained": sum(x["retained"] for x in group),
            "strategy": Counter(x["strategy"] for x in group),
            "actions": Counter(x["action"] for x in group),
        }
        for key in ["base", "new"]:
            result[name][key] = dict(
                tokens=mean(x[key]["tokens"] for x in group),
                max=max(x[key]["tokens"] for x in group),
                **{
                    k: sum(x[key][k] for x in group) for k in ["backed", "wrong", "off"]
                },
            )
    (out / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), "utf8"
    )
    print(result["selected"], result["math"])


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
