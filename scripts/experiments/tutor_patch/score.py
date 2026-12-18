"""Offline replay of LongTutor's pinned single-field judge, with the network replaced."""

import json, hashlib, sys
from collections import Counter
from pathlib import Path
import numpy as np
from .prepare import H, load, dump, rows, write, digest, BUNDLE, code, ARMS
from ..tutor_handoff.content import avg, diff, FIELDS
from ..tutor_handoff.evaluate import interval


def checklog(root):
    p = root / "prep01"
    auth = load(root / "authorization.json")
    assert digest(p / "manifest.json") == auth["manifest"]
    for f, h in load(p / "manifest.json")["hashes"].items():
        assert digest(Path(f)) == h
    cfg = load(p / "config.json")
    texts = {x["hash"]: x for x in rows(p / "texts.jsonl")}
    assert len(texts) == 114
    for h, t in texts.items():
        assert h == code(t["id"], t["content"]) and t["score"] is None
        t.update(origin="pending", reason="")
    base = root / "content"
    slots = [load(f) for f in sorted((base / "slots").glob("*.json"))]
    assert [v["slot"] for v in slots] == list(range(1, len(slots) + 1))
    assert len(slots) <= auth["cap"] == 125
    calls = {}
    graded = {}
    phases = {}
    for f in sorted(base.glob("*/config.json")):
        d = f.parent
        stage = load(f)
        assert all(stage[k] == a for k, a in cfg.items()) and stage["hidden"]
        assert stage["script"] == digest(Path(__file__).with_name("judge.py"))
        assert stage["approval"] == digest(root / "authorization.json")
        phase = load(d / "status.json")
        attempts = rows(d / "calls.jsonl")
        good = rows(d / "scores.jsonl") if (d / "scores.jsonl").exists() else []
        assert phase["planned"] == len(attempts) == len(rows(d / "todo.jsonl"))
        assert phase["success"] == len(good)
        phases[d.name] = phase
        for a in attempts:
            j = a["slot"]
            assert j not in calls and slots[j - 1]["stage"] == d.name
            assert all(slots[j - 1][k] == a[k] for k in ("i", "id", "hash", "slot"))
            x = texts[a["hash"]]
            assert x["id"] == a["id"] and x["i"] == a["i"] and not x["score"]
            if a.get("model"):
                assert a["model"] == cfg["judge"] and a["status"] == 200
            calls[j] = a
        for s in good:
            j = s["slot"]
            assert j not in graded and all(
                calls[j][k] == s[k] for k in ("i", "id", "hash")
            )
            graded[j] = s
    assert set(calls) == set(range(1, len(slots) + 1))
    assert {x["hash"] for x in slots} == {h for h, t in texts.items() if not t["score"]}
    sys.path.insert(0, str(BUNDLE / "upstream"))
    import compute_ai_tutor_eval_metrics as grader

    gold = {v["_key"]: v["content"] for v in rows(BUNDLE / "gold.jsonl")}
    g = grader.GradeConfig(cfg["judge"], 0, 2500, 1, False)

    # Replace the entire network call by a byte-for-byte request check and raw stored text.
    def replay(**kw):
        assert kw.pop("max_retries") == 1 and not kw.pop("debug")
        body = {k: kw[k] for k in ("model", "messages", "temperature")}
        body.update(
            response_format={"type": "json_object"},
            max_tokens=kw["max_completion_tokens"],
            thinking={"type": "disabled"},
        )
        assert (
            hashlib.sha256(json.dumps(body, ensure_ascii=False).encode()).hexdigest()
            == slot["payload"]
        )
        return a["raw"]

    grader.chat_completion_with_retry = replay
    for slot in slots:
        j = slot["slot"]
        a = calls[j]
        t = texts[slot["hash"]]
        if "raw" not in a:
            assert j not in graded
            continue
        score, reason, err = grader._grade_content_with_gpt(
            g, grader._norm_text(t["content"]), grader._norm_text(gold[t["id"]])
        )
        if j not in graded:
            assert err or score is None
            continue
        assert not err and score == graded[j]["score"] and reason == graded[j]["reason"]
        assert t["origin"] == "pending" and all(1 <= score[k] <= 5 for k in FIELDS)
        t.update(score=score, origin="new", slot=j, reason=reason)
    usage = {
        k: sum((a.get("usage") or {}).get(k, 0) for a in calls.values())
        for k in ["prompt_tokens", "completion_tokens", "total_tokens"]
    }
    report = dict(
        endpoint=cfg["endpoint"],
        judge=cfg["judge"],
        upstream=cfg["upstream"],
        phases=phases,
        used=len(calls),
        status=Counter(str(x.get("status")) for x in calls.values()),
        with_usage=sum(bool(x.get("usage")) for x in calls.values()),
        usage=usage,
        origins=Counter(t["origin"] for t in texts.values()),
    )
    return texts, report


def panels(root, texts):
    orig = rows(H / "grade01/paired.jsonl")
    cached = {x["hash"]: x for x in rows(H / "grade01/audited.jsonl")}
    near = load(H / "verify02/near.json")
    data = []
    for t in rows(root / "prep01/plan.jsonl"):
        i = t["i"]
        old = orig[i - 1]
        assert (
            old["q"] == t["q"]
            and old["i"] == i
            and t["actions"]["original"] == old["actions"]["full"]
        )
        subset = {k: texts[h] for k, h in t["actions"].items()}
        subset.update({"old_" + m: cached[h] for m, h in old["actions"].items()})
        for r in subset.values():
            assert r["i"] == i and r["id"] == subset["original"]["id"]
        data.append(
            dict(
                i=i,
                q=t["q"],
                extent=t["extent"],
                category=t["category"],
                d=t["d"],
                distinct=near[t["q"]][0] < 0.7,
                same_length=abs(
                    t["stats"]["fix"]["chars"] - t["stats"]["wording"]["chars"]
                )
                <= 5,
                close_edits=abs(
                    t["stats"]["fix"]["distance"] - t["stats"]["wording"]["distance"]
                )
                <= 5,
                in_budget=max(t["stats"][m]["tokens"] for m in ARMS) <= 192,
                limited=t["stats"]["fix"]["distance"] <= 15,
                stats=t["stats"],
                scores={
                    m: dict(
                        avg=avg(s["score"]), **(s["score"] or dict.fromkeys(FIELDS))
                    )
                    for m, s in subset.items()
                },
            )
        )
    return data


def paired(data, a, b, k="avg"):
    qs = [r["q"] for r in data]
    x, y = ([r["scores"][m][k] for r in data] for m in [a, b])
    r = diff([a] * len(qs), [b] * len(qs), qs, x, y)
    del r["changed_only"]
    complete = [abs(u - v) for u, v in zip(x, y) if u is not None and v is not None]
    r.update(mae=float(np.mean(complete)) if complete else None)
    # Monte Carlo paired sign test under cluster exchangeability. Two-sided.
    if r["rated"] == r["n"]:
        _, idx = np.unique(qs, return_inverse=True)
        totals = np.bincount(idx, weights=np.subtract(x, y))
        gen = np.random.default_rng(1216)
        draws = gen.choice([-1.0, 1.0], size=(50000, len(totals))) @ totals
        r["p_flip"] = (1 + int(np.sum(abs(draws) >= abs(sum(totals))))) / 50001
    return r


def summarize(data):
    stats = {}
    for m in data[0]["scores"]:
        stats[m] = {}
        for k in ["avg", *FIELDS]:
            v = [r["scores"][m][k] for r in data if r["scores"][m][k] is not None]
            missing = len(data) - len(v)
            stats[m][k] = dict(
                missing=missing,
                mean=float(np.mean(v)) if v else None,
                bounds=[(sum(v) + c * missing) / len(data) for c in [1, 5]],
            )
    comp = {}
    for a, b in [
        ("fix", "wording"),
        ("fix", "original"),
        ("wording", "original"),
        ("original", "old_full"),
        ("fix", "old_full"),
    ] + [("fix", f"old_{k}") for k in ["live3", "fixed3", "static", "ask110"]]:
        comp[a + "-" + b] = {k: paired(data, a, b, k) for k in ["avg", *FIELDS]}
    conditions = {
        k: [t for t in data if t[k]]
        for k in ["distinct", "same_length", "close_edits", "in_budget", "limited"]
    }
    conditions.update(
        {k: [t for t in data if t["extent"] == k] for k in ["关系", "扩改", "争议"]}
    )
    conditions["no_disclosure"] = [t for t in data if not t["d"]]
    conditions["less_disputed"] = [t for t in data if t["extent"] != "争议"]
    subset = {
        k: dict(
            ids=[t["i"] for t in d],
            primary=paired(d, "fix", "wording"),
            before=paired(d, "fix", "original"),
        )
        for k, d in conditions.items()
        if d
    }
    return dict(stats=stats, comp=comp, subset=subset)


def run(out):
    out.mkdir()
    root = out.parent
    texts, report = checklog(root)
    dump(out / "usage.json", report)
    write(out / "audited.jsonl", texts.values())
    data = panels(root, texts)
    write(out / "paired.jsonl", data)
    z = summarize(data)
    dump(out / "results.json", z)
    print(report)
    print(z["comp"]["fix-wording"]["avg"])
    files = [
        Path(__file__),
        root / "prep01/manifest.json",
        root / "authorization.json",
        root / "研究约定.md",
        H / "grade01/audited.jsonl",
        H / "grade01/paired.jsonl",
        H / "verify02/near.json",
        *sorted((root / "content").rglob("*.json*")),
    ]
    dump(out / "lock.json", {str(f): digest(f) for f in files})


if __name__ == "__main__":
    run(Path(sys.argv[1]))
