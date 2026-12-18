"""Validate released public harness, controls and counterfactual factual queries."""

from collections import Counter
from pathlib import Path

from .audit import macro, paired, verified
from .experiment import data, dump, inputs, lines, packet, root, start
from .features import fields
from .harness import Harness, screen
from .memory import memory_root, solve


def numerical_test(hist):
    # Generated from date-specific exercise sets without reading any reference.
    events = [(j, fields(s), s) for j, s in enumerate(hist, 1)]
    dates = Counter(h["date"].date() for _, h, _ in events)
    day = dates.most_common(1)[0][0]
    q = f"在{day}当天，答对的题目一共有多少道？请列出题号。"
    active = [j for j, h, _ in events if h["date"].date() == day]
    idx = active[0] - 1
    cases = []
    for flip in (False, True):
        seq = list(hist)
        if flip:
            stem, mark = seq[idx].rsplit("结果: ", 1)
            seq[idx] = stem + "结果: " + ("正确" if mark == "错误" else "错误")
        correct = [j for j in active if seq[j - 1].endswith("结果: 正确")]
        expect = [seq[j - 1].splitlines()[0] for j in correct]
        plan = solve(q, [(j, fields(s), s) for j, s in enumerate(seq, 1)])
        if correct:
            assert plan and plan["positions"] == correct
            assert plan["answer"] == str(len(correct)) + "道，题号为" + ", ".join(
                expect
            )
        elif plan:
            raise ValueError("fabricated positive")
        cases.append(plan)
    assert cases[0] != cases[1]
    return {"query": q, "flipped": idx + 1, "plans": cases}


def run(out):
    R, raw = inputs()
    model = Harness()
    cache = {
        r["_key"]: r
        for p in ["transfer_temporal/system", "system/adaptive"]
        for r in data.read_jsonl(memory_root / p / "predictions.jsonl")
    }
    original = data.read_jsonl(verified / "public_readout.jsonl")
    guide = root / "harness_audit_20261216_r2/paired.jsonl"
    dump(
        out / "config.json",
        {
            "ids": [p["id"] for p in R[420:]],
            "code": {
                p.name: data.digest(p) for p in Path(__file__).parent.glob("*.py")
            },
            "previous": data.digest(guide),
            "seed": 42,
            "judge_calls": 0,
            "bootstrap": 10000,
        },
    )
    answers = []
    perturb = []
    for i, (r, p, o) in enumerate(zip(R[420:], raw[420:], original, strict=True)):
        key = r["id"]
        public = {"sample_id": key, "messages": p["messages"][:2]}
        a = model.predict(public, cache[key])
        cur, h = packet.tb.cc.unpack(public)
        assert o["id"] == key == a["id"] and o["memory"] == a["memory"]
        assert (
            a["prefix_candidate"] == o["prediction"]
            and screen(r, o["positions"]) == a["positions"]
        )
        assert all(
            fields(h[j - 1])["date"] < fields(cur)["date"] for j in a["positions"]
        )
        if i % 20 == 0:
            altered = dict(
                public,
                messages=[
                    *public["messages"],
                    {"role": "assistant", "content": "fake target"},
                ],
                teacher_privileged="unavailable",
            )
            assert a == model.predict(altered, cache[key])
        answers.append(a)
        perturb.append(dict(id=key, **numerical_test(h)))
        if i % 50 == 0:
            print(i, flush=True)
    lines(out / "public.jsonl", answers)
    lines(out / "perturb.jsonl", perturb)
    info = data.read_jsonl(guide)
    records = []
    for r in info:
        i = r["index"]
        result = {
            "id": r["id"],
            "qid": r["qid"],
            "positions": screen(R[i], r["orig"]["hybrid"]),
            "old_positions": r["orig"]["alternating"],
        }
        if i < 420:
            result["method"] = r["method"]
        else:
            pred = answers[i - 420]
            assert (
                result["positions"] == pred["positions"] and result["id"] == pred["id"]
            )
            result.update(
                gold=r["gold"],
                old=r["old"],
                reason=r["reason"],
                content=r["content"],
                prefix=pred["prefix_candidate"],
                strict=pred["strict_candidate"],
                released=pred["prediction"],
                ties=r["ties"],
            )
        records.append(result)
    lines(out / "paired.jsonl", records)
    report = {}
    for part, panel in [
        ("method84", records[:84]),
        ("stage", records[84:224]),
        ("dev", records[224:]),
    ]:
        s = {
            "n": len(panel),
            "lengths": dict(Counter(len(x["positions"]) for x in panel)),
        }
        if part != "method84":
            for m in ("old", "prefix", "strict", "released"):
                s[m] = macro(panel, [r[m] for r in panel])
            print(
                part,
                [
                    (m, s[m]["correct"], s[m]["macro_f1"])
                    for m in ["old", "prefix", "strict", "released"]
                ],
            )
        for head in ["method"] if part == "method84" else ["reason", "content"]:
            valid = [r for r in panel if r[head]]
            s[head] = paired(
                valid,
                *[
                    [bool(set(r[head]) & set(r[key])) for r in valid]
                    for key in ["old_positions", "positions"]
                ],
            )
            print(part, head, s[head]["new"], s["lengths"])
        report[part] = s
    report["generated"] = {
        "pairs": len(perturb),
        "defer": sum(plan is None for a in perturb for plan in a["plans"]),
    }
    dump(out / "summary.json", report)


if __name__ == "__main__":
    start(run)
