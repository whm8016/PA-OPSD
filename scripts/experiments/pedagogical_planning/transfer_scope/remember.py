"""Selective memory improvements, no query index, no gold in deployment. Reuse the frozen old answer."""

import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from ..event_readout.features import dates, grams, ids, timing
from ..event_readout.refine import signals
from .common import go, lines, read, root, sha, write


def history(row):
    return [
        {
            "qid": e["q"],
            "tags": set(e["tags"]),
            "concepts": e["tags"],
            "date": datetime.fromisoformat(e["time"]),
            "body": e["body"],
            "result": "正确" if e["ok"] else "错误",
            "ok": e["ok"],
        }
        for e in row["hist"]
    ]


def flags(q, ev):
    numbers = set(ids(q))
    timed, inside = timing(q)
    candidates = [
        v
        for v in ev
        if (not numbers or v["qid"] in numbers) and (not timed or inside(v["date"]))
    ]
    g = grams(q)
    gramscore = max((len(grams(e["body"]) & g) for e in candidates), default=0)
    quoted = re.findall("[“‘「]([^”’」]{2,40})[”’」]", q)
    present = any(
        t in e["body"] or t in e["concepts"] for e in candidates for t in quoted
    )
    return [
        float(bool(numbers)),
        float(timed),
        float(not candidates and bool(timed or numbers)),
        float(len(candidates) == 1),
        min(gramscore, 12) / 10,
        gramscore / max(1, len(g)),
        float(bool(quoted)),
        float(present),
        float(bool(quoted) and not present),
        float("当前" in q),
        float(any(e["qid"] == ev[-1]["qid"] for e in candidates) and bool(numbers)),
        float(
            bool(
                re.search(
                    "是否|有没有|提及|提到过|明确给出|哪种颜色|什么颜色|具体选择|选了|学生的答案|学生填写",
                    q,
                )
            )
        ),
    ]


def training(meta, history_rows, train, size):
    text = []
    x = []
    y = []
    groups = []
    types = []
    for i, (r, row, t) in enumerate(
        zip(meta[:size], history_rows[:size], train[:size], strict=True)
    ):
        assert r["id"] == row["id"] == t["id"]
        ev = history(row)

        def add(q, v, label, source, group=r["cluster"]):
            text.append(signals(q))
            x.append(flags(q, v))
            y.append(label)
            groups.append(group)
            types.append(source)

        for q, ref in zip(r["qs"], t["memory"], strict=True):
            add(q, ev, int(ref.startswith(("Unknown", "未知"))), "original")
        # An answerable and an unanswerable copy of exactly the same query.
        freq = Counter(v["qid"] for v in ev)
        item = next(v for v in ev[:-1] if freq[v["qid"]] == 1)
        query = f"请问记录[{item['qid']}]中是否有明确的作答结果？若有请给出。"
        add(query, ev, 0, "present")
        add(query, [v for v in ev if v != item], 1, "absent")
    return np.array(text), np.array(x), np.array(y), np.array(groups), np.array(types)


def fit(text, x, y):
    vec = TfidfVectorizer(
        analyzer="char", ngram_range=(1, 3), sublinear_tf=True, min_df=2
    )
    z = hstack([vec.fit_transform(text), x * 0.55], format="csr")
    clf = LogisticRegression(alpha=0.08, max_iter=800).fit(z, y)
    assert np.isfinite(clf.coef_).all() and np.linalg.norm(clf.coef_) > 0
    return vec, clf


def score(model, text, x):
    vec, clf = model
    return clf.predict_proba(hstack([vec.transform(text), x * 0.55], format="csr"))[
        :, 1
    ]


def scope(q, ev):
    # Only complete chronological counts or explicit finite lists.
    if re.search(
        r"正确率|准确率|比率|多少天|多久|不同|去重|除了|排除|差值|间隔|统计特征|分别有|过去|总时长|最近|第几|连续|最早|最后|前[一二三四五六七八九十\d]|知识点分别|对应的知识点|哪些知识点|知识点名称|哪几个知识点|平均|具体内容|出现了几次|多少种|一共几种|题干|时间戳|作答时间|是否|有没有|各有|各自",
        q,
    ):
        return
    request = len(re.findall("多少|几道|几次|几个|几条", q))
    if request > 1:
        return
    count = bool(request or re.search("总数|数量|次数|总题数", q))
    listing = bool(
        re.search("题号|编号|ID|哪几|哪些题|列出|哪些记录", q, re.IGNORECASE)
    )
    status = bool(
        re.search(
            "结果如何|结果分别|分别是正确|按.*顺序.*结果|各题.*结果|及其结果|及结果|分别.*结果|每道题.*结果|正误|对错情况|列出.{0,20}和结果",
            q,
        )
    )
    if not (count or listing or status):
        return
    if not re.search("题|记录|作答|答对|做对|回答|练习|做错|答错", q):
        return
    cur = ev[-1]
    before = bool(re.search(r"(?:当前|本题).{0,20}(?:之前|以前)", q))
    explicit = set(ids(q))
    for t in re.findall(r"ID[:：]\s*([\d、,， ]+)", q, re.IGNORECASE):
        explicit.update(re.findall(r"\d+", t))
    if before:
        explicit.discard(cur["qid"])
    if re.search(r"\]\s*(?:至|到|[-~—])\s*\[", q):
        return
    if explicit and len(explicit) == 1 and "所有" not in q:
        return
    if not explicit.issubset({v["qid"] for v in ev}):
        return
    # Related-view reconstruction uses only the public tags.
    base = [i for i, e in enumerate(ev[:-1]) if cur["tags"] & e["tags"]]
    if explicit:
        base = [i for i, e in enumerate(ev[:-1]) if e["qid"] in explicit]
    if (
        not before
        and not re.search("不含当前|不包括当前", q)
        and (cur["qid"] in explicit or re.search("含当前|包括当前|含本题|包括本题", q))
    ):
        base.append(len(ev) - 1)
    has_time, inside = timing(q)
    ds = dates.findall(q)
    if len(ds) > 2:
        return
    if (
        len(ds) == 1
        and re.search(r"(之前|以前|之后|以后)", q)
        and not before
        and not re.search(r"\d:\d", q)
    ):
        return
    if not ds and re.search(r"月|年|日", q):
        return
    tags = set().union(*(e["tags"] for e in ev))
    mentioned = {z for z in tags if z in q and len(z) > 1}
    mentioned = {z for z in mentioned if not any(z in k and k != z for k in mentioned)}
    if re.search("知识点|包含|有关|涉及|关于|相关|属于|题型", q) and not (
        mentioned or explicit
    ):
        return
    if not (has_time or mentioned or explicit):
        return
    if not (mentioned or explicit) and re.search(
        r"[“‘「]", re.sub("[“‘]?(正确|错误|做对|做错)[”’]?", "", q)
    ):
        return
    kept = []
    for i in base:
        e = ev[i]
        if has_time and not inside(e["date"]):
            continue
        if (
            mentioned
            and not explicit
            and not (mentioned & e["tags"] if "或" in q else mentioned <= e["tags"])
        ):
            continue
        if "填空题" in q and not e["body"].startswith("填空"):
            continue
        if "单选题" in q and not e["body"].startswith("单选"):
            continue
        kept.append(i)
    if not kept:
        return
    yes = bool(re.search("答对|做对|正确", q))
    no = bool(re.search("答错|做错|错误|错题", q))
    if yes and no and not status:
        return
    selected = kept if yes == no else [i for i in kept if ev[i]["ok"] == yes]
    two = "其中" in q
    if two and (not listing or yes == no or not count):
        return
    listed = "、".join(
        "[" + ev[i]["qid"] + "]" + (ev[i]["result"] if status else "") for i in selected
    )
    if two:
        answer = (
            f"共{len(kept)}道，"
            + ("答对" if yes else "答错")
            + "的题号为"
            + (listed or "无")
        )
    elif count and (listing or status):
        answer = f"{len(selected)}道" + ("，" + listed if listed else "")
    elif count:
        answer = str(len(selected))
    else:
        answer = listed or "无"
    return {
        "answer": answer,
        "positions": [i + 1 for i in selected],
        "all_positions": [i + 1 for i in kept],
        "certificate": ["count" if count else "list", status, two],
        "explicit": bool(explicit),
        "timed": has_time,
    }


def revise(q, ev, baseline, confidence, threshold):
    cand = scope(q, ev)
    # Preserve old free-form extraction. Never use query number to infer unanswerability.
    new = baseline
    op = "keep"
    if cand and confidence < 0.5:
        new = cand["answer"]
        op = "scope"
    elif confidence >= threshold and not cand:
        new = "Unknown"
        op = "abstain"
    return {"answer": new, "op": op, "candidate": cand, "confidence": float(confidence)}


def run(out, folder, *args):
    short = "short" in args
    d = Path(folder)
    size = 64 if short else 420
    meta = list(read(d / "samples.jsonl"))
    hist = list(read(d / "public.jsonl"))
    train = list(read(d / "supervision.jsonl"))
    text, x, y, groups, types = training(meta, hist, train, size)
    prob = np.zeros(len(y))
    for a, b in GroupKFold(n_splits=5).split(x, y, groups):
        assert set(groups[a]).isdisjoint(groups[b])
        prob[b] = score(fit(text[a], x[a], y[a]), text[b], x[b])
    natural = types == "original"
    answerable = natural & (y == 0)
    cuts = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99, 1.0]
    summary = {
        cut: {
            "false": int((answerable & (prob >= cut)).sum()),
            "true": int((natural & (y == 1) & (prob >= cut)).sum()),
        }
        for cut in cuts
    }
    threshold = next(
        cut for cut in cuts if summary[cut]["false"] <= 0.02 * answerable.sum()
    )
    model = fit(text, x, y)
    joblib.dump(model, out / "model.joblib")
    lines(
        out / "oof.jsonl",
        [
            {"question": q, "group": g, "label": int(label), "type": typ, "p": float(p)}
            for q, g, label, typ, p in zip(text, groups, y, types, prob, strict=True)
        ],
    )
    write(
        out / "selection.json",
        {
            "cuts": summary,
            "threshold": threshold,
            "answerable": int(answerable.sum()),
            "natural_unknown": int(sum(natural & (y == 1))),
            "matched_correct": int(
                sum(
                    (prob[types == "present"] < threshold)
                    & (prob[types == "absent"] >= threshold)
                )
            ),
        },
    )
    print("threshold", threshold, summary[threshold])
    if short:
        for i in range(size):
            for q in meta[i]["qs"]:
                scope(q, history(hist[i]))
        return
    baseline = root / "harness_memory_20261216_r4/blind.jsonl"
    preds = []
    for r, v, prev in zip(meta[420:], hist[420:], read(baseline), strict=True):
        assert (
            r["id"] == prev["id"] == v["id"]
            and prev["q"] == r["qs"]
            and len(r["qs"]) == 3
        )
        ev = history(v)
        qs = r["qs"]
        conf = score(
            model, [signals(q) for q in qs], np.array([flags(q, ev) for q in qs])
        )
        result = [
            revise(q, ev, a, b, threshold)
            for q, a, b in zip(qs, prev["after"], conf, strict=True)
        ]
        preds.append(
            {"id": r["id"], "questions": qs, "old": prev["after"], "new": result}
        )
    lines(out / "predictions.jsonl", preds)
    write(
        out / "receipt.json",
        {
            "baseline": sha(baseline),
            "predictions": sha(out / "predictions.jsonl"),
            "changed": sum(
                a != v["answer"]
                for r in preds
                for a, v in zip(r["old"], r["new"], strict=True)
            ),
        },
    )


if __name__ == "__main__":
    go(run)
