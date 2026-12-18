"""Offline audit of original function, payload and content grades. No credentials."""

from pathlib import Path
import hashlib, json, sys
import numpy as np
from collections import Counter
from .pack import rows, load, write, dump, digest, G
from .prepare import METHODS, DIMS, BUNDLE, code
from .evaluate import interval

FIELDS = DIMS + ["overall_score"]


def avg(s):
    return sum(s[k] for k in DIMS) / 4 if s else None


def checklog(root):
    p = root / "prep01"
    auth = load(root / "authorization.json")
    assert digest(p / "manifest.json") == auth["manifest"]
    for f, h in load(p / "manifest.json")["hashes"].items():
        assert digest(Path(f)) == h
    cfg = load(p / "config.json")
    texts = {x["hash"]: x for x in rows(p / "texts.jsonl")}
    assert len(texts) == 302
    old = {
        r["id"]: r for r in rows(G / "evaluation/scores.jsonl") if r["arm"] == "uniform"
    }
    for h, t in texts.items():
        assert h == code(t["id"], t["content"])
        if t["score"]:
            assert t["score"] == old[t["id"]]["content_scores"]
            t.update(origin="cached", reason=old[t["id"]].get("reason", ""))
        else:
            t.update(origin="pending", reason="")
    base = root / "content"
    slots = [load(f) for f in sorted((base / "slots").glob("*.json"))]
    assert [v["slot"] for v in slots] == list(range(1, len(slots) + 1))
    assert len(slots) <= auth["cap"] == 180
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


def diff(a, b, qs, left, right):
    ds = []
    lo = []
    hi = []
    changed = []
    known = []
    indices = []
    for i, (x, y) in enumerate(zip(left, right, strict=True)):
        if a[i] != b[i]:
            changed.append(i)
        if a[i] == b[i]:
            d = 0.0
        elif x is None or y is None:
            lo.append((x or 1) - (y or 5))
            hi.append((x or 5) - (y or 1))
            continue
        else:
            d = x - y
            indices.append(i)
        ds.append(d)
        lo.append(d)
        hi.append(d)
        known.append(qs[i])
    return dict(
        n=len(a),
        changed=len(changed),
        rated=len(ds),
        wins=sum(x > 0 for x in ds),
        ties=ds.count(0),
        losses=sum(x < 0 for x in ds),
        bounds=[float(np.mean(lo)), float(np.mean(hi))],
        paired=interval(known, ds) if ds else None,
        changed_only=interval(
            [qs[i] for i in indices], [left[i] - right[i] for i in indices]
        )
        if indices
        else None,
    )


def summarize(data, texts):
    qs = [x["q"] for x in data]
    groups = {}
    diffs = {}
    for m in METHODS:
        rs = [texts[x["actions"][m]] for x in data]
        vals = [avg(r["score"]) for r in rs if r["score"]]
        miss = len(qs) - len(vals)
        groups[m] = dict(
            n=len(qs),
            missing=miss,
            avg=np.mean(vals) if vals else None,
            bounds=[(sum(vals) + miss * k) / len(qs) for k in [1, 5]],
            dims={
                k: np.mean([r["score"][k] for r in rs if r["score"]]) if vals else None
                for k in FIELDS
            },
            length=np.mean([len(r["content"]) for r in rs]),
        )
    for a, b in (
        [("live3", m) for m in METHODS if m != "live3"]
        + [(m, "full") for m in METHODS[2:]]
        + [("ask110", "static"), ("fixed3", "static"), ("fixed3", "ask110")]
    ):
        x, y = ([u["actions"][m] for u in data] for m in (a, b))
        diffs[a + "-" + b] = diff(
            x, y, qs, *[[avg(texts[h]["score"]) for h in ids] for ids in (x, y)]
        )
    return dict(n=len(qs), questions=len(set(qs)), groups=groups, diff=diffs)


def run(out):
    out.mkdir()
    root = out.parent
    texts, report = checklog(root)
    dump(out / "usage.json", report)
    write(out / "audited.jsonl", texts.values())
    plan = rows(root / "prep01/plan.jsonl")
    assert len(plan) == 140 and all(i == r["i"] for i, r in enumerate(plan, 1))
    for r in plan:
        for m, h in r["actions"].items():
            t = texts[h]
            assert t["i"] == r["i"] and m in t["methods"]
            if r["image"]:
                assert h == r["actions"]["full"]
    data = [
        dict(**z, scores={m: avg(texts[h]["score"]) for m, h in z["actions"].items()})
        for z in plan
    ]
    write(out / "paired.jsonl", data)
    near = load(root / "verify02/near.json")
    table = {}
    for k, sub in [
        ("all", data),
        ("plain", [x for x in data if not x["image"]]),
        ("distinct", [x for x in data if not x["image"] and near[x["q"]][0] < 0.70]),
    ]:
        table[k] = summarize(sub, texts)
    dump(out / "results.json", table)
    print(report)
    print(table["all"]["diff"]["live3-fixed3"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
