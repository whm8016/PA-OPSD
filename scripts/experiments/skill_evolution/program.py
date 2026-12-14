from itertools import product

from cases import ACTIONS, RULE, mine, record, rows


def execute(x, program):
    match, order, empty = program
    past = [z for z in x["history"] if not match or z[1] == x["k"]]
    if not past:
        return empty, None
    z = {
        "earliest": min(past),
        "first": past[0],
        "last": past[-1],
        "latest": max(past),
    }[order]
    return 1 - z[2], z


def induce(xs, preds):
    trials = []
    for p in product([False, True], ["first", "last", "earliest", "latest"], range(3)):
        scores = [execute(x, p)[0] for x in xs]
        won = sum(a == x["g"] != b for a, b, x in zip(scores, preds, xs))
        lost = sum(a != x["g"] == b for a, b, x in zip(scores, preds, xs))
        trials.append(
            {"program": p, "repaired": won, "broken": lost, "value": won - 2 * lost}
        )
    best = max(trials, key=lambda t: t["value"])
    return {
        **mine(xs, preds),
        "trials": trials,
        "program": best["program"],
        "value": best["value"],
    }


def compact(x, kind, skill):
    action, row = execute(x, skill["program"])
    if kind == "wrong":
        row = next(z for z in x["history"] if z[1] != x["k"])
        action = 1 - row[2]
    fact = record(row) if row else "没有该题的历史作答。"
    brief = [
        "最近同题答对，调用已有经验。",
        "最近同题答错，逐步检查。",
        "找不到同题，不要假设以前做过。",
    ][action]
    if kind == "extract":
        brief = ""
    if kind == "explicit":
        brief += f"请选择{ACTIONS[action]}。"
    return [
        {"role": "system", "content": "你是小学数学导师，根据记录选择下一步教学动作。"},
        {
            "role": "user",
            "content": f"本次错题[{x['k']}] {x['stem']}\n同题历史核验结果：{fact}\n{brief}\n{RULE}\n只输出动作字母。",
        },
    ]


def probe(run, r=1):
    xs = rows("source" + str(r))
    z, _ = run.evaluate(xs, "source")
    sk = induce(xs, [x["a"] for x in z])
    run.save("skill", sk)
    gate = rows("gate" + str(4 if r == 1 else r))
    perf = {}
    for k in ["bare", "generic", "manual", "wrong", "extract", "compact", "explicit"]:
        _, perf[k] = run.evaluate(gate, "gate_" + k, k, sk)

    def passed(k):
        p = perf[k]
        return (
            sk["value"] > 0
            and p[0] > max(perf[j][0] for j in ("bare", "generic", "wrong"))
            and p[1] >= perf["bare"][1]
            and p[3] >= perf["bare"][3]
            and p[0] >= len(gate) // 12
        )

    method = next((k for k in ["compact", "explicit"] if passed(k)), None)
    run.save("admission", {"passed": bool(method), "method": method, "metrics": perf})
    return method, sk


if __name__ == "__main__":
    import run

    run.init()
    probe(run)
