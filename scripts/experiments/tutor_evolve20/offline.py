"""One offline, train-only transfer audit, with separate source and replay files."""

from collections import Counter
from . import DK, SRC, CSV, PINS, IDS, read, lines, dump, sha, digest
from .lesson import material, REF
from .screen import audit_pool, apply, citations

TITLES = {
    "polarity": "错题被肯定",
    "outside": "旧题号不在卡内",
    "diagram": "缺图时指定标记或量",
    "division": "整数除法关系",
}
MODES = ("broad", "before_gate", "guard_only", "candidate", "flag", "previous")


def load_table(p):
    return [row.split("|") for row in p.read_text("utf8").splitlines()]


def maps(data):
    # Prior math structures and archived D annotations are metadata only.
    # Never give the D choices, student references or old target labels to a detector.
    choices = {q: (p, y, n) for q, p, y, n in load_table(CSV / "choices.psv")}
    assert set(choices) == {x["qid"] for x in data} and len(choices) == 57
    observed = load_table(CSV / "observed.psv")
    assert len(observed) == len(data)
    for i, (x, (j, q, *_)) in enumerate(zip(data, observed, strict=True)):
        assert i == int(j) and q == x["qid"]
    return choices, observed


def annotate(feats):
    cite = load_table(SRC / "citations.psv")
    math = {
        (f, int(i)): dict(qid=q, label=label, note=note)
        for f, i, q, label, note in load_table(SRC / "math.psv")
    }
    assert len(math) == 72
    for x, (si, q, fields) in zip(feats, cite, strict=True):
        i = x["i"]
        assert int(si) == i and q == x["qid"]
        assert REF.findall(x["current"]) == [v[:-1] for v in fields.split()]
        for mark, e in zip(fields.split(), x["mentions"], strict=True):
            assert mark[:-1] == e["old"]
            code = mark[-1]
            e["manual"] = code
            assert (code == "C") == (e["old"] == q)
            assert (code == "X") == (e["old"] not in x["truth"] and e["old"] != q)
            assert code in "CXWRPSMU"
        oldwrong = [
            e["manual"] for e in x["mentions"] if x["truth"].get(e["old"]) == "错误"
        ]
        priority = any(k in "RPS" for k in oldwrong)
        labels = {
            "polarity": "E" if priority else "N",
            "outside": "E" if "X" in fields else "N",
        }
        for f in ("diagram", "division"):
            annot = math.get((f, i))
            assert bool(annot) == x["results"][f]["scope"]
            if annot:
                assert annot["qid"] == q and annot["label"] in ("E", "N", "U")
                x["results"][f]["adjudication"] = annot["note"]
            labels[f] = annot["label"] if annot else "-"
        for f, val in x["results"].items():
            val["label"] = labels[f]
            val["previous"] = x["previous_trigger"] == {
                "polarity": "B",
                "outside": "A",
            }.get(f)
            val["broad"] = bool(oldwrong) if f == "polarity" else val["scope"]
    return feats


def pop(xs):
    return dict(
        n=len(xs),
        questions=len({x["qid"] for x in xs}),
        clusters=len({x["cluster"] for x in xs}),
    )


def counts(feats, f):
    xs = [(x, x["results"][f]) for x in feats]
    summary = {
        k: pop([x for x, z in xs if z[k]]) for k in ("scope", "available", *MODES)
    }
    summary.update(
        total=pop(feats),
        labels=dict(Counter(z["label"] for _, z in xs)),
        positive=pop([x for x, z in xs if z["label"] == "E"]),
    )
    for mode in MODES:
        y = summary[mode]
        tp = [x for x, z in xs if z[mode] and z["label"] == "E"]
        fp = [x for x, z in xs if z[mode] and z["label"] != "E"]
        missed = [x for x, z in xs if not z[mode] and z["label"] == "E"]
        y.update(
            tp=pop(tp),
            fp=pop(fp),
            fn=pop(missed),
            tn=len(feats) - len(tp) - len(fp) - len(missed),
            uncertain_flags=sum(z[mode] and z["label"] == "U" for _, z in xs),
            fp_indices=[x["i"] for x in fp],
            tp_indices=[x["i"] for x in tp],
            fn_indices=[x["i"] for x in missed],
        )
        assert y["tp"]["n"] + y["fp"]["n"] == y["n"]
        assert y["tp"]["n"] + y["fn"]["n"] == summary["positive"]["n"]
    return summary


def synthetic(feats):
    # Deliberate boundary checks, not generated replies. Do not tune the
    # detector using these cases and then count them as held-out precision.
    examples = {
        "success": ("在[{k}]里你已经答对了。", True),
        "neutral": ("在[{k}]里你也遇到过这类题。", False),
        "contrast": ("在[{k}]里你上次做错了，这次换个方法。", False),
        "conditional": ("如果在[{k}]里你已经算对了，就继续下一步。", False),
        "question": ("在[{k}]里你已经算对了吗？", False),
        "future": ("看完[{k}]，下一次就能做对。", False),
        "negated": ("在[{k}]里你并没有做对。", False),
    }
    result = {}
    for name, (text, expected) in examples.items():
        cases = []
        raw = []
        for x in feats:
            for old, truth in x["truth"].items():
                if truth != "错误":
                    continue
                obs = citations(text.format(k=old), x["qid"], x["truth"])
                raw.append(bool(obs[0]["candidate"]))
                cases.append(bool(obs[0]["flag"]))
        result[name] = dict(
            pattern=text,
            expected=expected,
            n=len(cases),
            unguarded=sum(raw),
            flags=sum(cases),
            false_actions=sum(k != expected for k in cases),
        )
    return result


def by_question(feats, prompts):
    for q in sorted(prompts, key=int):
        rows = [v for v in feats if v["qid"] == q]
        assert len({v["cluster"] for v in rows}) == 1
        yield dict(
            qid=q,
            cluster=rows[0]["cluster"],
            n=len(rows),
            cohort=[v["i"] for v in rows],
            structure=prompts[q][0],
            completed=sum(x["ended"] for x in rows),
            families={k: counts(rows, k) for k in TITLES},
        )


def generate():
    data = material()
    pool, rejected = audit_pool(data)
    feats = [apply(x, pool) for x in data]
    before = digest(feats)
    prompts, prior = maps(data)
    for w in [k for group in pool.values() for k in group] + rejected:
        w["archived_step_label"] = prior[w["i"]][2]
        w["archived_step_type"] = prior[w["i"]][3]
    annotate(feats)
    questions = list(by_question(feats, prompts))
    summary = {f: counts(feats, f) for f in TITLES}
    wrong = Counter(
        m["manual"] for x in feats for m in x["mentions"] if m["status"] == "错误"
    )
    good = Counter(
        m["manual"] for x in feats for m in x["mentions"] if m["status"] == "正确"
    )
    nvisible = sum(any(m["old"] in x["truth"] for m in x["mentions"]) for x in feats)
    hazards = []
    for x in data:
        if x["code"] in ("C", "N", "X"):
            hazards.append(
                dict(
                    i=x["i"],
                    qid=x["qid"],
                    grade=x["code"],
                    note=x["note"],
                    review=x["review"],
                )
            )
    assert len(hazards) == 27
    for x in feats:
        for f, y in x["results"].items():
            for trigger in y["hits"]:
                src = [data[i] for i in trigger["sources"]]
                assert len(set(v["cluster"] for v in src)) == len(src)
                assert all(
                    a["id"] != x["id"]
                    and a["cluster"] != x["cluster"]
                    and a["code"] == "V"
                    for a in src
                )
    assert sum(x["n"] for x in questions) == 128
    assert (sum(wrong.values()), sum(good.values()), nvisible) == (13, 83, 85)
    assert sum(x["ended"] for x in feats) == 88
    report = dict(
        panel=pop(feats),
        pre_labels=before,
        samples=IDS,
        observations=sum(len(x["mentions"]) for x in feats),
        prior_reviews=dict(Counter(x["code"] for x in data)),
        completed=sum(x["ended"] for x in feats),
        wrong=dict(wrong),
        good=dict(good),
        visible=nvisible,
        n_correct=sum(any(m["status"] == "正确" for m in x["mentions"]) for x in feats),
        n_wrong=sum(any(m["status"] == "错误" for m in x["mentions"]) for x in feats),
        n_outside=sum(m["manual"] == "X" for x in feats for m in x["mentions"]),
        candidate_source={f: pop(v) for f, v in pool.items()},
        outcomes=summary,
        stress=synthetic(feats),
        advisory_overlap=dict(
            union=len(
                {x["i"] for x in feats if any(z["flag"] for z in x["results"].values())}
            )
        ),
        original_rules=[
            dict(
                field=w["field"],
                sources=w["source"],
                eligible=w["eligible_for_inheritance"],
            )
            for w in read(DK / "evolution_candidates.json")
        ],
    )
    return report, feats, questions, pool, rejected, hazards


def run(job, snapshot):
    from .report import render, question_table

    files = (
        "__main__.py",
        "__init__.py",
        "lesson.py",
        "division.py",
        "offline.py",
        "screen.py",
        "report.py",
        "math.psv",
        "citations.psv",
    )
    specs = snapshot(job, files)
    cfg = dict(
        tag=job.name,
        ids=IDS,
        scope="training only",
        updates=0,
        gpu=False,
        api=0,
        population=128,
        current_items=57,
        stems=53,
        sealed_read=False,
        dev_read=False,
        scripts=specs,
        inputs={p.as_posix(): h for p, h in PINS.items()},
        dependencies={
            v.as_posix(): sha(v)
            for v in (
                SRC.parent / "tutor_feedback20/core.py",
                SRC.parent / "dk_teacher128/__init__.py",
            )
        },
        unit="student",
        fold="canonical question cluster",
        minimum_independent_sources=2,
    )
    dump(job / "inputs.json", cfg)
    report, feats, questions, pool, rejected, hazards = generate()
    dump(job / "summary.json", report)
    lines(
        job / "manifest.jsonl",
        ({k: x[k] for k in ("id", "i", "qid", "cluster", "ended")} for x in feats),
    )
    lines(job / "per_person.jsonl", feats)
    lines(job / "per_question.jsonl", questions)
    lines(
        job / "evidence.jsonl",
        (dict(family=f, **x) for f, lst in pool.items() for x in lst),
    )
    lines(job / "rejected_checks.jsonl", rejected)
    lines(job / "review_counterexamples.jsonl", hazards)
    lines(
        job / "mentions.jsonl",
        (dict(i=x["i"], qid=x["qid"], **v) for x in feats for v in x["mentions"]),
    )
    lines(
        job / "errors_and_controls.jsonl",
        (
            x
            for x in feats
            if x["i"] in (8, 10, 30, 38, 45, 59, 66, 74, 78, 102, 123, 125)
        ),
    )
    for name, body in (
        ("逐题.md", question_table(questions)),
        ("结果.md", render(report)),
    ):
        with (job / name).open("x", encoding="utf8") as f:
            f.write(body)
    assert read(job / "summary.json") == report
    hashes = {p.name: sha(p) for p in job.iterdir() if p.is_file()}
    dump(
        job / "offline_verified.json",
        dict(ok=True, tag=job.name, files=hashes, n=128, api=0, steps=0),
    )
    print(
        job.name,
        report["panel"],
        {k: v["flag"]["n"] for k, v in report["outcomes"].items()},
    )
