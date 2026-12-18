"""Hold firm the second reader panel and both versions before displaying any new stems."""

from collections import Counter
from math import comb

from .common import BASE, checked, data, dump, lines, sha
from .extension import adjust
from .structure import extract


def prediction(x):
    return dict(
        ratio={
            "none": "-",
            "plain": "P",
            "plus": "+",
            "minus": "M",
            "multiple": "X",
            "unknown": "?",
        }[x.ratio],
        flow={
            "none": "-",
            "transfer": "T",
            "mixed": "B",
            "out": "O",
            "in": "I",
            "unknown": "?",
        }[x.flow],
        target={
            "pair": "P",
            "total": "S",
            "before": "B",
            "after": "A",
            "single": "Q",
            "other": "Z",
        }[x.target],
    )


def change(test, base):
    n = sum(x != y for x, y in zip(test, base, strict=True))
    win = sum(x and not y for x, y in zip(test, base, strict=True))
    p = min(1, 2 * sum(comb(n, j) for j in range(min(win, n - win) + 1)) / (2**n))
    return dict(
        n=len(test),
        original=sum(base),
        extension=sum(test),
        win=win,
        loss=n - win,
        unchanged=len(test) - n,
        paired_two_sided=p,
    )


def run(out, inventory, freeze, history, mode, origin=None):
    assert mode in ("lock", "score")
    key = data.read_json(checked(freeze, "lock.json"))
    for k, digest in key["codes"].items():
        assert data.digest(out / "code" / (k + ".py")) == digest
    settings = dict(
        code=data.digest(out / "code" / "extension.py"),
        stage=data.digest(out / "code" / "second.py"),
        rubric=data.digest(BASE / "审题口径.md"),
        plan=data.digest(BASE / "第二批审题约定.md"),
        strata={"ratio": 40, "flow": 40, "other": 20},
        inventory=inventory,
        freeze=freeze,
        history=history,
    )
    dump(out / "settings.json", settings)
    if mode == "lock":
        items = data.read_jsonl(checked(inventory, "items.jsonl"))
        groups = data.read_json(checked(history, "clusters.json"))
        old = data.read_jsonl(checked(inventory, "review.jsonl")) + data.read_jsonl(
            checked(freeze, "audit_only_certificates.jsonl")
        )
        blocked = {groups[x["q"]]["cluster"] for x in old}
        selected, used = [], set()
        for kind, n in settings["strata"].items():
            found = 0
            for row in sorted(items, key=lambda r: sha("second-1218/" + r["q"])):
                c = groups[row["q"]]
                if (
                    row["group"] != kind
                    or c["split"] != "audit"
                    or c["cluster"] in used | blocked
                ):
                    continue
                used.add(c["cluster"])
                selected.append(dict(q=row["q"], body=row["body"]))
                found += 1
                if found == n:
                    break
            assert found == n
        assert len(used) == len(selected) == 100 and not used & blocked
        ordered = sorted(selected, key=lambda r: sha("second-review-1218/" + r["q"]))
        lines(out / "review.jsonl", ordered)
        fields = []
        for r in ordered:
            old, new = extract(r["body"]), adjust(r["body"])
            fields.append(
                dict(
                    q=r["q"],
                    cluster=groups[r["q"]]["cluster"],
                    baseline=prediction(old),
                    extension=prediction(new),
                    evidence=new.evidence,
                )
            )
        lines(out / "predictions.jsonl", fields)
        dump(
            out / "lock.json",
            dict(
                used=sorted(used),
                blocked=sorted(blocked),
                files={
                    f: data.digest(out / f)
                    for f in ("review.jsonl", "predictions.jsonl", "settings.json")
                },
            ),
        )
        print("locked", len(fields))
        return
    assert settings == data.read_json(checked(origin, "settings.json"))
    lock = data.read_json(checked(origin, "lock.json"))
    for file, digest in lock["files"].items():
        assert data.digest(checked(origin, file)) == digest
    questions = data.read_jsonl(checked(origin, "review.jsonl"))
    estimates = data.read_jsonl(checked(origin, "predictions.jsonl"))
    label_file = BASE / "审题100.tsv"
    labels = label_file.read_text("utf8").splitlines()
    rows = []
    for r, p, line in zip(questions, estimates, labels, strict=True):
        q, ratio, flow, target, why = line.split(maxsplit=4)
        assert (
            q == p["q"] == r["q"]
            and ratio in ("-", "P", "+", "M", "X", "?")
            and flow in ("-", "T", "O", "I", "B", "?")
        )
        assert target in ("P", "S", "B", "A", "Q", "Z", "-", "?") and (
            target == "-"
        ) == (ratio == flow == "-")
        expected = dict(ratio=ratio, flow=flow, target=target)
        judged = {}
        for a in ("baseline", "extension"):
            judged[a] = {
                k: v == p[a][k] and v != "?"
                for k, v in expected.items()
                if k != "target" or v != "-"
            }
            judged[a]["joint"] = all(judged[a].values())
        rows.append(
            dict(**p, body=r["body"], expected=expected, why=why, judged=judged)
        )
    lines(out / "paired.jsonl", rows)
    result = dict(key=data.digest(label_file), reviewer="Codex", questions=len(rows))
    for label, items in (
        ("all", rows),
        ("in_scope", [r for r in rows if r["expected"]["target"] != "-"]),
        ("negative", [r for r in rows if r["expected"]["target"] == "-"]),
    ):
        result[label] = change(
            *[
                [r["judged"][a]["joint"] for r in items]
                for a in ("extension", "baseline")
            ]
        )
    for k in ("ratio", "flow", "target"):
        items = [r for r in rows if r["expected"][k] != "-"]
        result[k] = change(
            *[[r["judged"][a][k] for r in items] for a in ("extension", "baseline")]
        )
        if k != "target":
            result[k]["false_positive"] = {
                a: sum(
                    r["expected"][k] == "-" and r[a][k] not in ("-", "?") for r in rows
                )
                for a in ("baseline", "extension")
            }
    result["corrections"] = [
        r["q"]
        for r in rows
        if r["judged"]["extension"]["joint"] and not r["judged"]["baseline"]["joint"]
    ]
    result["regressions"] = [
        r["q"]
        for r in rows
        if r["judged"]["baseline"]["joint"] and not r["judged"]["extension"]["joint"]
    ]
    result["expected"] = {
        k: Counter(r["expected"][k] for r in rows) for k in ("ratio", "flow", "target")
    }
    dump(out / "results.json", result)
    print(result)
