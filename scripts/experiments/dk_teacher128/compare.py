"""Read only. Paired contrasts and direct checks, keeping every development row."""

import re
import sys
from collections import Counter

import numpy as np

from . import ARMS, R, card, dump, header, lines, load, qid, read, rows
from .checks import check_train
from .grade import KEYS, D, budget, last


def ledger(folder):
    claims = list(folder.glob("*.claim"))
    usage = Counter()
    errors = Counter()
    reasons = Counter()
    for p in claims:
        v = p.with_suffix(".json")
        if v.exists():
            x = read(v)
            assert x["model"] == "deepseek-v4-flash"
            reasons[x["choices"][0]["finish_reason"]] += 1
            for k in ["prompt_tokens", "completion_tokens", "total_tokens"]:
                usage[k] += x["usage"][k]
        elif p.with_suffix(".error").exists():
            errors[str(read(p.with_suffix(".error"))["status"])] += 1
        else:
            errors["unknown"] += 1
    return dict(
        claims=len(claims),
        usage=dict(usage),
        errors=dict(errors),
        reasons=dict(reasons),
    )


def flags(x, s):
    hist = {
        h.split("]")[0][1:]: h.split("结果: ")[-1].strip()
        for h in card(x)["可引用历史"]
    }
    cites = set(re.findall(r"[\[【]\s*([0-9]{2,})\s*[\]】]", s)) - {qid(x)}
    return dict(
        chars=len(s),
        image="image_" in header(x),
        cites=sorted(cites),
        unlisted=sorted(cites - hist.keys()),
        listed_wrong=sorted(k for k in cites & hist.keys() if hist[k] == "错误"),
        listed_correct=sorted(k for k in cites & hist.keys() if hist[k] == "正确"),
    )


def bootstrap(diff, ids):
    keys = sorted(set(ids))
    mp = {k: i for i, k in enumerate(keys)}
    ns = np.bincount([mp[k] for k in ids])
    sm = np.bincount([mp[k] for k in ids], weights=diff)
    draws = np.random.default_rng(42).integers(0, len(ns), size=(20000, len(ns)))
    return np.quantile(sm[draws].sum(1) / ns[draws].sum(1), [0.025, 0.975]).tolist()


def pair(a, b, ids):
    valid = ~(np.isnan(a) | np.isnan(b))
    z = (a - b)[valid]
    bounds = [
        float((np.nan_to_num(a, nan=l) - np.nan_to_num(b, nan=h)).mean())
        for l, h in ((1, 5), (5, 1))
    ]
    return dict(
        n=len(a),
        compared=len(z),
        mean=float(z.mean()) if len(z) else None,
        all_bounds=bounds,
        ci=bootstrap(z, ids) if valid.all() else None,
        win=int(sum(z > 0)),
        tie=int(sum(z == 0)),
        loss=int(sum(z < 0)),
    )


def collect():
    f, d = load()
    ids = [qid(x) for x in d]
    jobs = {}
    audit = {}
    score = {}
    led = {
        k: ledger(R / k)
        for k in ("demo", "demo_retry", "review", "review_retry", "content/calls")
    }
    assert budget()[0] <= 600 and budget()[1] <= 40
    for arm in ARMS:
        job = R / (arm + "01")
        check_train(job, arm, False)
        jobs[arm] = rows(D / (arm + ".jsonl"))
        assert [j["id"] for j in jobs[arm]] == [x["id"] for x in d]
        scores = [last(j).get("scores") for j in jobs[arm]]
        a = np.array(
            [[s[k] for k in KEYS] if s else [np.nan] * 5 for s in scores], float
        )
        score[arm] = np.column_stack((a[:, :4].mean(1), a))
        stat = read(job / "audit.json")
        flags_by_id = [flags(x, j["pred"]) for x, j in zip(d, jobs[arm])]
        audit[arm] = dict(
            steps=read(job / "verified.json")["steps"],
            seconds=read(job / "result/done.json")["seconds"],
            success=sum(bool(s) for s in scores),
            avg=np.nanmean(score[arm], axis=0).tolist(),
            explicit=sum(bool(v["cites"]) for v in flags_by_id),
            unknown=sum(bool(v["unlisted"]) for v in flags_by_id),
            wrong=sum(bool(v["listed_wrong"]) for v in flags_by_id),
            chars=float(np.mean([v["chars"] for v in flags_by_id])),
            **stat,
        )
    assert len({x["student"] for x in audit.values()}) == 4
    assert len({str(x["diagnosis_fixed_offline"]) for x in audit.values()}) == 1
    comp = {}
    for a, b in [
        ("feedback", "joint"),
        ("demo", "continue"),
        ("demo", "joint"),
        ("joint", "continue"),
        ("feedback", "demo"),
    ]:
        comp[a + "-" + b] = {
            k: pair(score[a][:, i], score[b][:, i], ids)
            for i, k in enumerate(["mean4", *KEYS])
        }
        for v in (True, False):
            m = np.array([("image_" in header(x)) == v for x in d])
            comp[a + "-" + b]["image" if v else "text"] = pair(
                score[a][m, 0], score[b][m, 0], np.array(ids)[m].tolist()
            )
    return dict(groups=audit, pairs=comp, accounting=led, budget=budget()), jobs


if __name__ == "__main__":
    res, jobs = collect()
    for k, v in res["groups"].items():
        print(k, v["success"], v["avg"])
    for k, v in res["pairs"].items():
        print(k, v["mean4"])
    out = R / sys.argv[1]
    out.mkdir()
    dump(out / "paired.json", res)
    lines(
        out / "responses.jsonl",
        [
            {k: dict(**j[i], judgment=last(j[i])) for k, j in jobs.items()}
            for i in range(140)
        ],
    )
