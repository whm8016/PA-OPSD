"""Rebuild the offline diagnosis table independently using sklearn.metrics, no fitting."""

import sys, shutil, csv
from collections import Counter
from sklearn.metrics import f1_score, confusion_matrix
from .run import ROOT, b, panel
from .control import checked
from ..structure128.score import unique


def verify():
    b.official()
    ids, tr, _ = panel()
    prev = b.load(b.ROOT / "official01/payload/config.json")
    new = b.load(ROOT / "generate02/payload/config.json")
    assert new["ids"] == prev["ids"] and len(new["ids"]) == 140
    for k, h in new["files"].items():
        assert b.sha(ROOT / "generate02/payload" / k) == h
        if not k.startswith("adapter_"):
            assert h == prev["files"][k]
    for name in (
        "plain02",
        "generate02",
        "cache02",
        "joint_dev01",
        "plain_dev01",
        "joint_fit01",
        "prior_short01",
        "prior_smoke01",
    ):
        checked(ROOT / name)
    assert b.load(ROOT / "plain02/payload/train.json") == tr
    arm = b.load(ROOT / "prior01/payload/train.json")
    assert arm == b.load(ROOT / "prior02/payload/train.json")
    checked(ROOT / "prior02")
    checked(ROOT / "prior_dev02")
    extra = b.load(ROOT / "prior_dev02/payload/config.json")
    assert extra["ids"] == prev["ids"] and extra["source"] == "prior02"
    for k, h in extra["files"].items():
        assert b.sha(ROOT / "prior_dev02/payload" / k) == h
        if not k.startswith("adapter_"):
            assert h == prev["files"][k]
        else:
            assert b.sha(ROOT / "prior02/result/adapter" / k) == h
    assert len(arm) == len(tr) == 128
    assert all(x["prompt"] == y["prompt"] and x["i"] == y["i"] for x, y in zip(arm, tr))
    labels = unique(b.ARCH / "gold.jsonl")
    d = b.load(ROOT / "prior_compare02/table.json")
    g = [labels[k]["diagnosis"] for k in ids["dev"]]
    results = {}
    for tag, f in [
        ("base", b.ARCH / "base.jsonl"),
        ("joint", b.ROOT / "official01/result/pred.jsonl"),
        ("generate02", ROOT / "generate02/result/pred.jsonl"),
        ("prior_dev02", ROOT / "prior_dev02/result/pred.jsonl"),
    ]:
        pred = unique(f)
        assert set(pred) == set(ids["dev"]) == set(labels)
        p = [pred[k]["diagnosis"] for k in ids["dev"]]
        union = f1_score(g, p, average="macro", zero_division=0)
        fixed = f1_score(g, p, labels=b.LABELS, average="macro", zero_division=0)
        m = d["metrics"][tag]
        assert (
            abs(union - m["official_set_f1"]) < 1e-12
            and abs(fixed - m["fixed_four"]) < 1e-12
        )
        matrix = confusion_matrix(g, p, labels=b.LABELS + [""])
        assert int(matrix.sum()) == 140 and int(matrix.trace()) == m["correct"]
        assert matrix.tolist()[:4] == [
            [m["confusion"][l].get(k, 0) for k in b.LABELS + [""]] for l in b.LABELS
        ]
        results[tag] = dict(
            official_label_set=union,
            fixed=fixed,
            counts=dict(Counter(p)),
            matrix=matrix.tolist(),
        )
    a = list(
        csv.DictReader(
            (ROOT / "transfer01/迁移不足14人.csv").open(encoding="utf-8-sig")
        )
    )
    assert len(a) == len(set(r["索引"] for r in a)) == 14
    assert all(r["纯SFT"] == r["联合组"] for r in a)
    counts = b.load(ROOT / "transfer01/checks.json")["counts"]
    assert counts["严格更早"] + counts["仅同刻"] == 14
    return dict(
        checked_inputs=128,
        checked_predictions=140 * 4,
        gold=Counter(g),
        order=b.LABELS + [""],
        results=results,
        api=0,
        transfer=counts,
    )


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    ans = verify()
    b.save(out / "verified.json", ans)
    (out / "status").write_text("complete")
    print(ans["gold"], ans["transfer"])
