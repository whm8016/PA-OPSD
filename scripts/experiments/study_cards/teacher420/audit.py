"""Independent replay of the panel and field-level delta audit."""

import sys, json
from .panel import root, obj, sha, read, raw, pk, ss, pr, dump, prompt
from ..classifier_content import features, unpack
import numpy as np
from collections import Counter
from ...diagnoser_evidence.evidence import fields


def check(plan):
    meta = obj(plan / "plan.json")
    assert (
        sha(plan / "tasks.jsonl") == meta["tasks"]
        and sha(plan / "cases.jsonl") == meta["cases"]
    )
    cases = {v["row"]: v for v in read(plan / "cases.jsonl")}
    tasks = {(t["i"], t["arm"]): t for t in read(plan / "tasks.jsonl")}
    count = Counter()
    for i, x in cases.items():
        r = raw[i - 1]
        row = pk[r["sample_id"]]
        c, h = unpack(r)
        cf = fields(c)
        _, d, _ = features(c, h, (np.zeros(0), np.zeros(0)))
        assert d == json.loads(
            row["public"][1]["content"].split("学情记录\n")[1].split("\n预测诊断：")[0]
        )
        assert len(h) == 199 and cf["qid"] == x["qid"] and cf["result"] == "错误"
        correct = [
            fields(t)
            for t in d["可引用历史"]
            if fields(t)["result"] == "正确" and fields(t)["qid"] != cf["qid"]
        ]
        top = max(
            correct,
            key=lambda t: (
                len(set(t["concepts"]).intersection(cf["concepts"])),
                t["date"],
                t["qid"],
            ),
        )
        assert top["qid"] == x["old"] and fields(h[x["old_event"] - 1]) == top
        peer = cases[x["peer"]]
        assert peer["qid"] == x["qid"] and peer["peer"] == i and peer["new"] != x["new"]
        count[x["mode"]] += 1
        count["first_positive"] += ss[i - 1]["positive"][0] == x["new"]
        count["changed"] += x["changed"]
        for arm in "ABMPX":
            z = tasks[i, "B" if arm == "A" and not x["changed"] else arm]
            chat = z["chat"]
            assert (
                z["prompt"] == prompt(chat) and len(z["prompt"]) <= meta["max_prompt"]
            )
            sysmsg, user = chat
            assert sysmsg == row["public"][0]
            a, b = user["content"].split("\n学情记录\n")
            card, tail = b.split("\n预测诊断：")
            assert a == "当前题\n" + c and tail.startswith(
                row["public"][1]["content"].split("\n预测诊断：")[1]
                + "\n教师备课（不照抄）\n数学切入点："
                + row["private"]
                + "\n"
            )
            name = "old" if arm == "A" else "new"
            text = h[x[name + "_event"] - 1]
            assert json.loads(card) == dict(d, 可引用历史=[text])
            t = fields(text)
            assert (
                t["date"] < cf["date"]
                and t["result"] == "正确"
                and t["qid"] == x[name] != cf["qid"]
            )
            assert "[" + x[name] + "]题过渡" in tail and "绝不提过去" not in tail
            assert ("数学联系：" in tail) == (arm in "MPX")
            assert ("追问重点：" in tail) == (arm in "PX")
            if arm == "M":
                p = pr[x["new"], x["qid"]]
                assert (
                    user["content"]
                    == tasks[i, "B"]["chat"][1]["content"]
                    + "\n数学联系："
                    + p["shared"]
                    + "。"
                    + p["delta"]
                )
            if arm in "PX":
                assert (
                    user["content"]
                    == tasks[i, "M"]["chat"][1]["content"]
                    + "\n追问重点："
                    + (x if arm == "P" else peer)["focus"]
                )
            ref = json.loads(r["messages"][-1]["content"])
            assert (
                ref["content"] not in user["content"]
                and ref["reason"] not in user["content"]
            )
            count["positions"] += 1
    assert len(cases) == 32 and count["positions"] == 160 and count["changed"] == 26
    return dict(count, api=0, updates=0, plan=sha(plan / "plan.json"))


if __name__ == "__main__":
    a = check(root / sys.argv[1])
    print(a)
    dump(root / (sys.argv[2] + ".json"), a)
