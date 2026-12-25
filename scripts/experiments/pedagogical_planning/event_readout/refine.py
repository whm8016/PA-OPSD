"""Exploratory structured decoding. Inputs are public text and already frozen pointer scores."""

import json
import re
import shutil
import sys
import traceback
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import features as f
from .learn import digits, norm
from .run import LABELS, lines, read, release, sha, source, truth, write


def single(e, q):
    opt = re.search(r"选项\s*([A-D])|([A-D])\s*选项", q)
    fields = f.answers(e)
    if opt:
        fields["option"] = fields.get(opt[1] or opt[2], "Unknown")
    stem = fields["stem"]
    nums = re.findall(r"\d+(?:\.\d+)?", stem)
    if nums:
        fields["numbers"] = ", ".join(nums)
        fields["last"] = nums[-1]
        fields["first"] = nums[0]
        # tie break by local mention overlap; select a literal span, never solve the problem.
        span = []
        for m in re.finditer(r"\d+(?:\.\d+)?", stem):
            nearby = stem[max(0, m.start() - 7) : m.end() + 7]
            span.append((len(f.grams(nearby) & f.grams(q)), m[0]))
        fields["local"] = max(span, key=lambda x: x[0])[1]
    return {k: v for k, v in fields.items() if len(k) > 1}


def scope(ev, q):
    ids = set(f.ids(q))
    if re.search(r"ID[:：]", q, re.IGNORECASE):
        for s in re.findall(r"ID[:：]\s*([\d、,， ]+)", q, re.IGNORECASE):
            ids.update(re.findall(r"\d+", s))
    has_time, inside = f.timing(q)
    tags = set().union(*(e["tags"] for e in ev))
    wanted = {t for t in tags if len(t) > 1 and t in q}
    wanted = {t for t in wanted if not any(t in z and t != z for z in wanted)}
    yes = bool(re.search(r"答对|正确(?!率)|做对|全对", q))
    no = bool(re.search(r"答错|错误|做错|不正确", q))
    current = bool(re.search(r"包括当前|含当前|含本题|包括本题", q))
    ix = []
    for i, e in enumerate(ev):
        if i == len(ev) - 1 and e["qid"] not in ids and not current:
            continue
        if ids and e["qid"] not in ids:
            continue
        if has_time and not inside(e["date"]):
            continue
        if not ids and wanted and not wanted.intersection(e["tags"]):
            continue
        ix.append(i)
    if not (ids or has_time or wanted):
        return None
    return ix, [i for i in ix if yes == no or ev[i]["ok"] == yes]


def multiple(ev, q, prob):
    parts = scope(ev, q)
    if parts is None:
        full = ix = np.flatnonzero(prob >= 0.5).tolist()
    else:
        full, ix = parts
    chosen = [ev[i] for i in ix]
    tagged = ", ".join("[" + e["qid"] + "]" for e in chosen)
    opts = {"count": f"{len(ix)}道"}
    if ix:
        opts.update(
            list=tagged,
            both=f"{len(ix)}道，题号为{tagged}",
            outcomes=f.render("outcomes", chosen),
            total=f"共{len(full)}道，符合条件的题号为{tagged}",
        )
    return opts, full, ix, parts is not None


def target(options, a):
    for k, v in options.items():
        if norm(v) == norm(a):
            return k
    if digits(a):
        for k, v in options.items():
            if digits(v) == digits(a):
                if k == "both" and re.search("正确|错误", a) and re.search("其中", a):
                    continue
                if (
                    k == "list"
                    and re.search("正确|错误", a)
                    and "outcomes" in options
                    and len(re.findall("正确|错误", a)) >= 2
                ):
                    return "outcomes"
                return k
    return None


def signals(q):
    return (
        q
        + " "
        + " ".join(
            [
                tag * 3
                for tag, pat in [
                    ("计数", "几道|几次|多少|数量|总数"),
                    ("序号", "题号|编号|ID|哪些题"),
                    ("列举", "列出|分别|写出这些"),
                    ("逐题", "分别.*结果|每.*结果|结果分别"),
                    ("双问", "其中|并且|分别有"),
                    ("原题", "完整|题干|题目内容|原文"),
                    ("时间", "什么时间|何时|答题时间|时间是|日期是|几点"),
                    ("知识", "知识点是|哪些知识点|知识点有|知识点字段"),
                    ("选项", r"选项\s*[A-D]|[A-D]\s*选项"),
                    ("作答", "作答结果|答题结果|结果是|正确还是错误"),
                ]
                if re.search(pat, q, re.IGNORECASE)
            ]
        )
    )


def classifier(x, y):
    clf = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True),
        LogisticRegression(alpha=0.1, max_iter=800),
    )
    clf.fit(x, y)
    assert np.linalg.norm(clf[-1].coef_) > 0
    return clf


def decode(row, models):
    binary, one, many = models
    result = []
    for j, (q, options) in enumerate(zip(row["qs"], row["options"], strict=True)):
        # single vs aggregate is a learned decision. No memory slot, no gold.
        task = binary.predict([signals(q)])[0]
        mode = "unknown"
        a = "Unknown"
        pos = []
        if task != "unknown":
            kind = int(task)
            clf = [one, many][kind]
            opts = options[kind]
            mode = max(
                zip(clf.classes_, clf.predict_proba([signals(q)])[0], strict=True),
                key=lambda p: p[1] if p[0] in opts else -1,
            )[0]
            a = opts.get(mode, "Unknown")
            if kind == 0:
                pos = [row["top"][j]]
                if row["absent"][j]:
                    a = "Unknown"
                    pos = []
            else:
                pos = [i + 1 for i in row["selected"][j]]
        result.append(
            {
                "answer": a,
                "mode": str(mode),
                "positions": pos,
                "task": str(task),
                "scoped": row["scoped"][j],
            }
        )
    return result


def diag_features(h, c, it):
    s = f.summary(h, c)
    tag = c["tags"]
    r = [e for e in h if e["tags"] & tag]
    k = sum(e["ok"] for e in r)
    t = c["body"]
    q = it[c["qid"]]
    leaf = set(q["leaves"])
    extras = []
    for subset in (
        [e for e in r if leaf.intersection(it[e["qid"]]["leaves"])],
        [e for e in h if e["ops"] & c["ops"]],
        [e for e in h if len(e["grams"] & c["grams"]) > 4],
    ):
        extras.extend(
            [np.log1p(len(subset)), sum(e["ok"] for e in subset) / max(1, len(subset))]
        )
    extras.extend(
        [
            len(re.findall(pat, t))
            for pat in (
                "人|买|元|店|小时|钱|个|车|米|学校",
                "如果|若|那么|比|后来|现在|改变",
                "计算|求值|算式",
                r"\d+",
            )
        ]
    )
    return np.r_[s, np.log1p(len(r) - k), s[8] * s[9]], extras


def diagnose(train, test, y, out, view):
    # Train a 3-way broad category model and a separate binary fine decision.
    allrows = train + test
    core, ext = map(np.array, zip(*(r[view] for r in allrows)))
    n = len(y)
    vec = TfidfVectorizer(
        analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True
    )
    vec.fit([r["text"] for r in train])
    text = vec.transform([r["text"] for r in allrows])
    base = core[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 18, 19]]
    broad = ExtraTreesClassifier(
        n_estimators=256, min_samples_leaf=4, max_features=None, random_state=42
    ).fit(base[:n], np.minimum(y, 2))
    route = broad.predict(base[n:])
    use = np.flatnonzero(y >= 2)
    models = {"vec": vec, "broad": broad}
    for kind, z in [("plain", core), ("relative", np.c_[core, ext])]:
        scale = StandardScaler().fit(z[use])
        b = scale.transform(z)
        v = hstack(
            [text, b[:, : core.shape[1]] * 0.25, b[:, core.shape[1] :] * 0.12],
            format="csr",
        )
        model = LogisticRegression(alpha=1, class_weight="balanced", max_iter=800).fit(
            v[use], y[use]
        )
        models[kind] = (scale, model)
        assert np.linalg.norm(model.coef_) > 0 and len(broad.estimators_) == 256
        pred = np.where(route == 2, model.predict(v[n:]), route)
        for r, k in zip(test, pred, strict=True):
            r["diagnosis"][view + "_" + kind] = LABELS[k]
    joblib.dump(models, out / (view + ".joblib"))


def run(out, fit, short):
    assert (fit / "status").read_text() == "complete"
    assert (
        sha(fit / "predictions.jsonl")
        == json.loads((fit / "receipt.json").read_text())["digest"]
    )
    mat = np.load(fit / "scores.npz")["joint"]
    items = {v["question_id"]: v for v in read(release / "items.jsonl")}
    samples = list(read(fit / "samples.jsonl"))
    write(
        out / "config.json",
        {
            "short": short,
            "api": 0,
            "seed": 42,
            "base": sha(fit / "scores.npz"),
            "decoder": "plain and relative, rank fields with question-only classifier and scoped aggregation",
            "exploratory": True,
        },
    )
    lines(out / "samples.jsonl", samples)
    examples = [[], [], []]
    rows = []
    y = []
    weak = []
    for name in ["sft_memory_first"] + ([] if short else ["stage2", "dev_prompts"]):
        for i, t in enumerate(source(name)):
            if short and i >= 64:
                break
            j = len(rows)
            row = samples[j].copy()
            assert row["id"] == t["sample_id"]
            h, c, qs = f.unpack(t["messages"][1]["content"])
            e = h + [c]
            n = row["n"]
            row.update(
                prefix=diag_features(h, c, items),
                strict=diag_features(h[:n], c, items),
                text=c["body"],
                options=[],
                selected=[],
                scoped=[],
                absent=[],
                top=[],
                diagnosis={},
            )
            for q, pr in zip(qs, mat[j], strict=True):
                top = int(pr.argmax())
                one = single(e[top], q)
                many, _full, ix, scoped = multiple(e, q, pr)
                row["options"].append([one, many])
                row["selected"].append(ix)
                row["scoped"].append(scoped)
                row["top"].append(top + 1)
                row["absent"].append(bool(f.ids(q) and e[top]["qid"] not in f.ids(q)))
            rows.append(row)
            if name == "sft_memory_first":
                d, g = truth(t)
                y.append(LABELS.index(d))
                for k in range(3):
                    if k == 2 and not g[k].startswith("Unknown"):
                        continue
                    examples[0].append((signals(qs[k]), str(k) if k < 2 else "unknown"))
                    if k == 2:
                        continue
                    label = target(row["options"][k][k], g[k])
                    if label:
                        examples[k + 1].append((signals(qs[k]), label))
                        weak.append({"id": row["id"], "field": k, "mode": label})
    lines(out / "weak.jsonl", weak)
    models = [classifier(*zip(*data)) for data in examples]
    joblib.dump(models, out / "decode.joblib")
    write(out / "labels.json", [Counter(v for q, v in data) for data in examples])
    train = rows[: len(y)]
    test = rows[len(y) :] if not short else [dict(r) for r in train]
    for view in ("strict", "prefix"):
        diagnose(train, test, np.array(y), out, view)
    pred = []
    for r in test:
        pred.append(
            {"id": r["id"], "diagnosis": r["diagnosis"], "memory": decode(r, models)}
        )
    lines(out / "predictions.jsonl", pred)
    write(
        out / "receipt.json", {"digest": sha(out / "predictions.jsonl"), "n": len(pred)}
    )
    print("done", len(pred), [len(e) for e in examples])


if __name__ == "__main__":
    out, fit = map(Path, sys.argv[1:3])
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out)
    try:
        run(out, fit, "--short" in sys.argv)
        (out / "status").write_text("complete")
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise
