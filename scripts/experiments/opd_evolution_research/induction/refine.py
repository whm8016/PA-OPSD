"""Separate post-hoc, targeted induction after the open pass. Never rewrite first-pass verdicts."""

import subprocess, sys
from collections import Counter
from .collect import load_data, Local, OUT, read, dump, PLAN
from .synthesis import receipt, records, validate

# Selections made after inspecting source replies, never gate results.
SLICES = [
    ("明说做对但记录为错", [28, 54, 223, 343], [0, 80, 163]),
    (
        "声称知道学生的做法、排名、掌握时间或想法",
        [14, 156, 298, 305, 307, 35],
        [80, 234, 39],
    ),
    ("错误处理不等式边界、可行条件或题目指定顺序", [9, 178, 369, 5], [338, 43, 80]),
]
PROPOSE = """限定到指定症状，逐条检查提供的错误和正例。选择来自至少三个不同cluster、确实有该症状的bad，以及至少一个能保留局部好做法的good。建议描述一个实际可执行的操作与例外，不说泛泛的检查、鼓励，不照搬题号、数字、答案或固定开头。condition、action、except各不超过六十汉字。不能证明共同错误就返回空对象。严格格式 {"error":"具体失误","condition":"触发","action":"操作","except":"例外处理","bad":[rid整数],"good":[rid整数],"difference":"好在哪"}"""
CHECK = """分别查证原文和评估新建议，原文只是问题样本，并非待采用的建议。只在原文存在描述中的目标失误时把该rid加入confirmed_errors，正例只要存在要保留的局部做法就将rid加入useful_excerpts。再假设将来导师按建议而非原文工作，给出一条反例边界。仅考虑执行建议本身是否会新引入捏造、泄题、数学错误等，不将原文的问题计入建议风险。必须返回 {"confirmed_errors":[整数],"useful_excerpts":[整数],"evidence_reason":"逐条原因","new_harm":布尔,"harm_reason":"建议本身的风险判断","counterexample":"可能失效情形","try_on_new_tasks":布尔,"why":"是否值得独立验证"}。有效性目前未知，只判断是否值得测试。"""


def jobs(rt, phase, cs):
    def data(label, bad, good):
        return dict(symptom=label, bad=records(cs, bad), good=records(cs, good))

    if phase == "target":
        assert read(rt / "final.json")["usage"]["calls"] == 102
        return [[PROPOSE, data(*r)] for r in SLICES]
    assert phase == "scope"
    result = []
    for j, (label, bad, good) in enumerate(SLICES):
        f = rt / f"target_{j:03d}" / "answer.json"
        if not f.exists():
            continue
        c = read(f)
        if validate(c, dict(selected=bad, contrast=good), cs):
            continue
        result.append([CHECK, dict(candidate=c, **data(label, c["bad"], c["good"]))])
    for j in (2, 6):
        r = read(rt / "final.json")["results"][j]
        c = r["candidate"]
        result.append(
            [CHECK, dict(candidate=c, **data(r["label"], c["bad"], c["good"]))]
        )
    return result


def finish(rt, cs):
    results = []
    for j, (_, v) in enumerate(read(rt / "scope.json")):
        slot = rt / f"scope_{j:03d}"
        c = v["candidate"]
        a = read(slot / "answer.json") if (slot / "answer.json").exists() else {}
        b = a.get("confirmed_errors", [])
        g = a.get("useful_excerpts", [])
        ok = (
            set(b) <= set(c["bad"])
            and set(g) <= set(c["good"])
            and len({cs[i]["cluster"] for i in b}) >= 3
            and len(g) > 0
            and a.get("new_harm") is False
            and a.get("try_on_new_tasks") is True
            and bool(a.get("counterexample"))
        )
        results.append(
            dict(label=v["symptom"], candidate=c, review=a, worth_testing=ok)
        )
    counts = Counter()
    for f in rt.glob("*/*.claim"):
        v = receipt(f.parent)
        assert v
        counts["calls"] += 1
        counts[f.parent.name.split("_")[0]] += 1
        counts["truncated"] += v["finish_reason"] == "length"
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            counts[k] += v["usage"][k]
    assert (
        counts["calls"] <= 110
        and counts["check"] + counts["scope"] <= 12
        and counts["propose"] + counts["target"] <= 12
    )
    dump(
        rt / "followup.json",
        dict(usage=counts, results=results, validated=0, updates=0),
    )
    print(counts)


if __name__ == "__main__":
    op, name, phase, *args = sys.argv[1:]
    rt = OUT / name
    _, cs = load_data(rt)
    if phase == "finish":
        finish(rt, cs)
    else:
        if (rt / "followup.json").exists():
            raise PermissionError("Completed authorization")
        tasks = jobs(rt, phase, cs)
        assert (
            len(tasks) <= (3 if phase == "target" else 5)
            and args[0] == "bupt-110-" + PLAN
        )
        if op == "launch":
            dump(rt / (phase + ".json"), tasks)
            for j in range(len(tasks)):
                with (rt / f"{phase}_{j}.log").open("xb") as f:
                    p = subprocess.Popen(
                        [
                            sys.executable,
                            "-B",
                            "-u",
                            "-X",
                            "utf8",
                            "-m",
                            __package__ + ".refine",
                            "one",
                            name,
                            phase,
                            args[0],
                            str(j),
                        ],
                        stdin=subprocess.DEVNULL,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                    )
                    print(p.pid)
        else:
            j = int(args[1])
            assert tasks == read(rt / (phase + ".json"))
            slot = rt / f"{phase}_{j:03d}"
            slot.mkdir()
            assert len(list(rt.glob("*/*.claim"))) < 110
            dump(slot / "answer.json", Local(slot).ask(*tasks[j]))
